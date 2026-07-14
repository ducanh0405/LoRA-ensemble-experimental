import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                       'npy-append-array', 'scikit-learn', 'tqdm'])
print('OK')
import torch, torch.nn as nn

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_GPUS = torch.cuda.device_count()
print(f'Device : {DEVICE}  |  # GPUs : {N_GPUS}')
for i in range(N_GPUS):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name}  {p.total_memory/1e9:.1f} GB')
from pathlib import Path

# ------- Paths -------
# Adjust DATA_ROOT to match your Kaggle dataset name
DATA_ROOT  = Path('/kaggle/input/skin-cancer-mnist-ham10000')
OUTPUT_DIR = Path('/kaggle/working')
MODEL_DIR  = OUTPUT_DIR / 'models'
STATS_DIR  = OUTPUT_DIR / 'stats'
PLOT_DIR   = OUTPUT_DIR / 'plots'
for d in [MODEL_DIR, STATS_DIR, PLOT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ------- Hyper-parameters (from HAM10000 JSON settings) -------
CFG = dict(
    num_classes=7,
    input_size=(224, 224),
    num_workers=4,
    # Training
    max_epochs=65,
    max_steps=16315,
    steps_lr_warmup=500,
    learning_rate=1e-4,
    adam_betas=(0.9, 0.999),
    weight_decay=0.0,
    gradient_clip=1.0,
    training_batch_size=32,   # per GPU
    ENS_beta=0.9991,
    random_seed=42,
    use_amp=True,
    # LoRA
    lora_rank=4,
    xavier_gain=10.0,
)

LABEL_ENCODER = {'bkl':0, 'nv':1, 'df':2, 'mel':3, 'vasc':4, 'bcc':5, 'akiec':6}
print('Config loaded.')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(CFG['random_seed'])

# ------- Find metadata CSV -------
csv_candidates = list(DATA_ROOT.glob('**/*.csv'))
META_CSV = csv_candidates[0]
print(f'Metadata: {META_CSV}')

# ------- Build image lookup -------
image_lookup = {p.stem: p for p in DATA_ROOT.rglob('*.jpg')}
print(f'Images found: {len(image_lookup)}')

# ------- Load metadata -------
meta_df = pd.read_csv(META_CSV)
if 'image_id' not in meta_df.columns:
    meta_df = meta_df.rename(columns={'image': 'image_id'})
if 'dx' not in meta_df.columns:
    meta_df = meta_df.rename(columns={'cell_type': 'dx'})
meta_df['label'] = meta_df['dx'].map(LABEL_ENCODER).astype(int)
meta_df['path']  = meta_df['image_id'].map(image_lookup)
meta_df = meta_df.dropna(subset=['path']).reset_index(drop=True)
print(f'Valid samples: {len(meta_df)}')

# ------- Train/Val split (80/20, stratified by lesion) -------
if 'lesion_id' in meta_df.columns:
    uniq = meta_df.drop_duplicates('lesion_id')
    tr_l, va_l = train_test_split(uniq['lesion_id'].values, test_size=0.2,
                                   random_state=CFG['random_seed'],
                                   stratify=uniq['label'].values)
    train_df = meta_df[meta_df['lesion_id'].isin(tr_l)].reset_index(drop=True)
    val_df   = meta_df[meta_df['lesion_id'].isin(va_l)].reset_index(drop=True)
else:
    train_df, val_df = train_test_split(meta_df, test_size=0.2,
                                        random_state=CFG['random_seed'],
                                        stratify=meta_df['label'].values)
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

samples_per_class = [(train_df['label']==c).sum() for c in range(CFG['num_classes'])]
print(f'Train: {len(train_df)}  Val: {len(val_df)}')
print('Samples per class:', samples_per_class)
class HAM10000Dataset(Dataset):
    """HAM10000 skin lesion dataset — matches author's project_data_loader.py."""
    def __init__(self, df, transform=None):
        self.df, self.transform = df.reset_index(drop=True), transform
    def __len__(self):  return len(self.df)
    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(row['path']).convert('RGB')
        img   = torch.from_numpy(np.array(img)).permute(2,0,1).float()
        if self.transform:
            img = self.transform(img)
        return img, int(row['label'])

# Augmentation (matches author's data_augmentation.py)
train_tf = transforms.Compose([
    transforms.Normalize([0,0,0], [255,255,255]),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation((0, 180)),
    transforms.Resize(CFG['input_size'], antialias=True),
])
val_tf = transforms.Compose([
    transforms.Normalize([0,0,0], [255,255,255]),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize(CFG['input_size'], antialias=True),
])

eff_bs = CFG['training_batch_size'] * max(1, N_GPUS)
print(f'Effective batch size: {eff_bs} ({CFG["training_batch_size"]} × {max(1,N_GPUS)} GPUs)')

train_loader = DataLoader(HAM10000Dataset(train_df, train_tf),
    batch_size=eff_bs, shuffle=True, num_workers=CFG['num_workers'],
    pin_memory=True, drop_last=True)
val_loader   = DataLoader(HAM10000Dataset(val_df, val_tf),
    batch_size=32*max(1,N_GPUS), shuffle=False,
    num_workers=CFG['num_workers'], pin_memory=True)

print(f'Train batches: {len(train_loader)}  Val batches: {len(val_loader)}')
def ens_class_weights(nr_classes, samples_per_class, beta):
    """Mirrors data/utils_data.py::class_weights_effective_num_of_samples."""
    eff    = 1.0 - np.power(beta, samples_per_class)
    w      = (1.0 - beta) / np.array(eff)
    w      = w / w.sum() * nr_classes
    w      = w / w.sum()
    return w

cw = ens_class_weights(CFG['num_classes'], samples_per_class, CFG['ENS_beta'])
cw_tensor = torch.tensor(cw, dtype=torch.float32).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=cw_tensor)
print('Class weights (ENS):', np.round(cw, 4))
from typing import Optional, Tuple
class MultiHeadAttention(nn.Module):
    """
    Custom MultiHeadAttention module, to allow for LoRA to be added to the model,
    as this is not possible with the default PyTorch implementation.

    The constructor and forward pass function signature are taken from the PyTorch implementation.
    Most of the properties and forward pass implementation are copied from the PyTorch implementation.
    This is done to allow insertion of this class into pretrained PyTorch models, by replacing their MultiHeadAttention
    implementation with this one.

    The set_loaded_weights function is added to allow setting model weights from pretrained models.
    The implementation is such that it is compatible with the PyTorch implementation.
    """

    # NOTE: If there are errors with needing the other functions the PyTorch implementation offers make this
    # a subclass of nn.modules.activation.MultiHeadAttention and overload constructor and forward pass

    def __init__(self, embed_dim, num_head, dropout=0.0, bias=True, add_bias_kv=False,
                 kdim=None, vdim=None, batch_first=False, device=None, dtype=None) -> None:
        """
        Initialize the Multi-Headed Attention module

        Parameters
        ----------
        embed_dim : int
            Total dimension of the model
        num_head : int
            Number of attention heads. Embed_dim will be split across attention heads.
        dropout : float, optional
            Dropout probability on attention weights, by default 0.0
        bias : bool, optional
            Whether to add bias to the input and output projection layers, by default True
        add_bias_kv : bool, optional
            Whether to add bias to the key and value sequences, by default False
        kdim : int, optional
            Number of features in key, by default None. Uses embed_dim if None
        vdim : int, optional
            Number of features in value, by default None. Uses embed_dim if None
        batch_first : bool, optional
            Whether the input and output tensors are provided in batch_first format, by default False

        Credit
        ------
        Documentation and function signature largely taken from the PyTorch implementation.
        Most of the code and properties are copied from the PyTorch implementation.
        """

        # Call super constructor
        super(MultiHeadAttention, self).__init__()

        # Set the embedding dimensions according to the torch implementation
        self.embed_dim = embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim

        # Define number of heads
        self.num_head = num_head

        # Set dropout
        self.dropout = dropout

        self.batch_first = batch_first

        # Set the dimensions of each head
        self.head_dim = embed_dim // num_head
        assert self.head_dim * num_head == self.embed_dim, "embed_dim must be divisible by num_heads"

        # Set the bias flags
        self.bias = bias
        self.add_bias_kv = add_bias_kv

        # Define the linear layers
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=self.bias, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.embed_dim, self.kdim, bias=self.add_bias_kv, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.embed_dim, self.vdim, bias=self.add_bias_kv, device=device, dtype=dtype)

        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False, device=device, dtype=dtype)

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            key_padding_mask: Optional[Tensor] = None,
            need_weights: bool = True,
            attn_mask: Optional[Tensor] = None,
            average_attn_weights: bool = True,
            is_casual: bool = False
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Forward pass of the Multi-Headed Attention module

        query : Tensor
            Query embeddings of shape :math:`(L, E_q)` for unbatched input, :math:`(L, N, E_q)` when ``batch_first=False``
            or :math:`(N, L, E_q)` when ``batch_first=True``, where :math:`L` is the target sequence length,
            :math:`N` is the batch size, and :math:`E_q` is the query embedding dimension ``embed_dim``.
            Queries are compared against key-value pairs to produce the output.
            See "Attention Is All You Need" for more details.
        key : Tensor
            Key embeddings of shape :math:`(S, E_k)` for unbatched input, :math:`(S, N, E_k)` when ``batch_first=False``
            or :math:`(N, S, E_k)` when ``batch_first=True``, where :math:`S` is the source sequence length,
            :math:`N` is the batch size, and :math:`E_k` is the key embedding dimension ``kdim``.
            See "Attention Is All You Need" for more details.
        value : Tensor
            Value embeddings of shape :math:`(S, E_v)` for unbatched input, :math:`(S, N, E_v)` when
            ``batch_first=False`` or :math:`(N, S, E_v)` when ``batch_first=True``, where :math:`S` is the source
            sequence length, :math:`N` is the batch size, and :math:`E_v` is the value embedding dimension ``vdim``.
            See "Attention Is All You Need" for more details.
        key_padding_mask : Tensor, optional
            If specified, a mask of shape :math:`(N, S)` indicating which elements within ``key``
            to ignore for the purpose of attention (i.e. treat as "padding"). For unbatched `query`, shape should be :math:`(S)`.
            Binary and float masks are supported.
            For a binary mask, a ``True`` value indicates that the corresponding ``key`` value will be ignored for
            the purpose of attention. For a float mask, it will be directly added to the corresponding ``key`` value.
        need_weights : bool, optional
            If specified, returns ``attn_output_weights`` in addition to ``attn_outputs``.
            Set ``need_weights=False`` to use the optimized ``scaled_dot_product_attention``
            and achieve the best performance for MHA.
            Default: ``True``.
        attn_mask : Tensor, optional
            If specified, a 2D or 3D mask preventing attention to certain positions. Must be of shape
            :math:`(L, S)` or :math:`(N\cdot\text{num\_heads}, L, S)`, where :math:`N` is the batch size,
            :math:`L` is the target sequence length, and :math:`S` is the source sequence length. A 2D mask will be
            broadcast across the batch while a 3D mask allows for a different mask for each entry in the batch.
            Binary and float masks are supported. For a binary mask, a ``True`` value indicates that the
            corresponding position is not allowed to attend. For a float mask, the mask values will be added to
            the attention weight.
            If both attn_mask and key_padding_mask are supplied, their types should match.
        average_attn_weights : bool, optional
            If true, indicates that the returned ``attn_weights`` should be averaged across
            heads. Otherwise, ``attn_weights`` are provided separately per head. Note that this flag only has an
            effect when ``need_weights=True``. Default: ``True`` (i.e. average weights across heads)
        is_causal : bool, optional
            If specified, applies a causal mask as attention mask.
            Default: ``False``.
            Warning:
            ``is_causal`` provides a hint that ``attn_mask`` is the
            causal mask. Providing incorrect hints can result in
            incorrect execution, including forward and backward
            compatibility.

        Returns
        -------
        attn_output: Tensor
            Attention outputs of shape :math:`(L, E)` when input is unbatched,
            :math:`(L, N, E)` when ``batch_first=False`` or :math:`(N, L, E)` when ``batch_first=True``,
            where :math:`L` is the target sequence length, :math:`N` is the batch size, and :math:`E` is the
            embedding dimension ``embed_dim``.
        attn_output_weights: Tensor, optional
            Only returned when ``need_weights=True``. If ``average_attn_weights=True``,
            returns attention weights averaged across heads of shape :math:`(L, S)` when input is unbatched or
            :math:`(N, L, S)`, where :math:`N` is the batch size, :math:`L` is the target sequence length, and
            :math:`S` is the source sequence length. If ``average_attn_weights=False``, returns attention weights per
            head of shape :math:`(\text{num\_heads}, L, S)` when input is unbatched or :math:`(N, \text{num\_heads}, L, S)`.

        Credit
        ------
        Documentation and function signature taken from the PyTorch documentation.
        """

        # Check if data is batched
        is_batched = query.dim() == 3

        # Set the masks if necessary
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query.dtype
        )

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        # Check for nested tensors. This is also not supported by PyTorches basic implementation
        any_nested = query.is_nested or key.is_nested or value.is_nested
        assert not any_nested, "This MultiheadAttention implementation does not support NestedTensor"

        if self.batch_first and is_batched:
            # Make sure transpose does not affect is operation
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = (x.transpose(1, 0) for x in (query, key))
                    value = key
            else:
                query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        # If data is unbatched unsqueeze at batch dimension to ensure they have same dimension as batched inputs
        # Before returning the data is squeezed again to ensure output dimension matches expectation
        if not is_batched:
            query.unsqueeze(1)
            key.unsqueeze(1)
            value.unsqueeze(1)
            if key_padding_mask is not None:
                key_padding_mask.unsqueeze(1)

        # Run the input projections
        q, k, v = self.q_proj(query), self.k_proj(key), self.v_proj(value)

        # Get the necessary shape variables
        target_len, batch_size, _ = query.shape
        source_len = key.shape[0]

        # Ensure correct shape of the attention mask
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                correct_2d_size = (target_len, source_len)
                if attn_mask.shape != correct_2d_size:
                    raise RuntimeError(
                        f"The size of the 2D attn_mask is expected to be {correct_2d_size}, but got {attn_mask.shape}")
                attn_mask = attn_mask.unsqueeze(0)
            elif attn_mask.dim() == 3:
                correct_3d_size = (batch_size * self.num_head, target_len, source_len)
                if attn_mask.shape != correct_3d_size:
                    raise RuntimeError(
                        f"The size of the 3D attn_mask is expected to be {correct_3d_size}, but got {attn_mask.shape}")
            else:
                raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")

        # If bias is present pad the mask to include the bias column in the weight matrix
        if self.add_bias_kv:
            if attn_mask is not None:
                attn_mask = F.pad(attn_mask, (0, 1))
            if key_padding_mask is not None:
                key_padding_mask = F.pad(key_padding_mask, (0, 1))

        # Create views for all heads
        q = q.view(target_len, batch_size * self.num_head, self.head_dim).transpose(0, 1)
        k = k.view(source_len, batch_size * self.num_head, self.head_dim).transpose(0, 1)
        v = v.view(source_len, batch_size * self.num_head, self.head_dim).transpose(0, 1)

        source_len = k.size(1)

        # Ensure proper masks
        if key_padding_mask is not None:
            assert key_padding_mask.shape == (batch_size, source_len), \
                f"expecting key_padding_mask shape of {(batch_size, source_len)}, but got {key_padding_mask.shape}"
            key_padding_mask = key_padding_mask.view(batch_size, 1, 1, source_len). \
                expand(-1, self.num_head, -1, -1).reshape(batch_size * self.num_head, 1, source_len)
            if attn_mask is None:
                attn_mask = key_padding_mask
            else:
                attn_mask = attn_mask + key_padding_mask

        # Disable dropout if inference
        if not self.training:
            dropout = 0.0
        else:
            dropout = self.dropout

        # Ensure proper dimension of attention mask
        if attn_mask is not None:
            if attn_mask.size(0) == 1 and attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(0)
            else:
                attn_mask = attn_mask.view(batch_size, self.num_head, -1, source_len)

        # Create views pe head
        q = q.view(batch_size, self.num_head, target_len, self.head_dim)
        k = k.view(batch_size, self.num_head, source_len, self.head_dim)
        v = v.view(batch_size, self.num_head, source_len, self.head_dim)

        # Get attention scores using the original scaled dot product attention
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout, is_casual)
        # Reset shape of attention output to proper shape
        is_ensemble_lora = isinstance(self.out_proj, EnsembleLoRA)
        attn_output = attn_output.permute(2, 0, 1, 3).contiguous()

        # If model is a LoRA Ensemble need to be able to recover the batch dimension separately
        if is_ensemble_lora:
            attn_output = attn_output.view(target_len, batch_size, self.embed_dim)
        else:
            attn_output = attn_output.view(batch_size * target_len, self.embed_dim)

        # Perform output projection
        attn_output = self.out_proj(attn_output)

        # If model is a LoRA Ensemble batch dimension and target length were never collapsed
        if not is_ensemble_lora:
            attn_output = attn_output.view(target_len, batch_size, attn_output.size(1))

        # If data was not batched, squeeze again to match expected output shape
        if not is_batched:
            attn_output.squeeze(1)

        # If batch dimension was first dimension set it as such again
        if self.batch_first and is_batched:
            attn_output = attn_output.transpose(1, 0)

        return attn_output, None

    def set_loaded_weights(
            self,
            out_proj_weight: Tensor,
            qkv_same_dim: bool,
            in_proj_weight: Optional[Tensor] = None,
            q_proj_weight: Optional[Tensor] = None,
            k_proj_weight: Optional[Tensor] = None,
            v_proj_weight: Optional[Tensor] = None,
            in_proj_bias: Optional[Tensor] = None,
            out_proj_bias: Optional[Tensor] = None,
            bias_k: Optional[Tensor] = None,
            bias_v: Optional[Tensor] = None,
    ) -> None:
        """
        Set the loaded weights to the model

        Parameters
        ----------
        out_proj_weight : Tensor
            The output projection weights
        qkv_same_dim : bool
            Whether the query, key, and value projections have the same dimension
        in_proj_weight : Tensor, optional
            The input projection weights, by default None
            Must be provided if qkv_same_dim is True
        q_proj_weight : Tensor, optional
            The query projection weights, by default None
            Must be provided if qkv_same_dim is False
        k_proj_weight : Tensor, optional
            The key projection weights, by default None
            Must be provided if qkv_same_dim is False
        v_proj_weight : Tensor, optional
            The value projection weights, by default None
            Must be provided if qkv_same_dim is False
        in_proj_bias : Tensor, optional
            The input projection bias, by default None
            Must be provided if self.bias is True
        out_proj_bias : Tensor, optional
            The output projection bias, by default None
            Must be provided if self.bias is True
        bias_k : Tensor, optional
            The key projection bias, by default None
            Must be provided if self.add_bias_kv is True
        bias_v : Tensor, optional
            The value projection bias, by default None
            Must be provided if self.add_bias_kv is True
        """

        # If query, key and value have the same dimension, the in_proj_weight is merged
        if qkv_same_dim:
            # Check correct input
            if in_proj_weight is None:
                raise ValueError("in_proj_weight must be provided if qkv_same_dim is True")

            # Split in_proj_weight into three separate projection weights
            q_proj_weight, k_proj_weight, v_proj_weight = in_proj_weight.chunk(3)

            # If there bias is used, split the bias into three parts
            if self.bias:
                q_proj_bias, k_proj_bias, v_proj_bias = in_proj_bias.chunk(3)
        else:
            # If query, key and value have different dimensions, the weights are provided separately
            if any([q_proj_weight is None, k_proj_weight is None, v_proj_weight is None]):
                # Ensure all weights are provided
                raise ValueError(
                    "q_proj_weight, k_proj_weight, and v_proj_weight must be provided if qkv_same_dim is False")

        # Check if bias is used and if so if it is provided
        if self.bias and any([in_proj_bias is None, out_proj_bias is None]):
            raise ValueError("in_proj_bias and out_proj_bias must be provided if self.bias is True")

        # Check if k and v have bias and if so if it is provided
        if self.add_bias_kv and any([bias_k is None, bias_v is None]):
            raise ValueError("k_bias and v_bias must be provided if self.add_bias_kv is True")

        # Set the new weights without adding gradient connections
        with torch.no_grad():
            # Set the weights
            self.q_proj.weight = nn.Parameter(q_proj_weight)
            self.k_proj.weight = nn.Parameter(k_proj_weight)
            self.v_proj.weight = nn.Parameter(v_proj_weight)
            self.out_proj.weight = nn.Parameter(out_proj_weight)

            # Set the biases if used
            if self.bias:
                self.q_proj.bias = nn.Parameter(q_proj_bias)
                self.k_proj.bias = nn.Parameter(k_proj_bias)
                self.v_proj.bias = nn.Parameter(v_proj_bias)
                self.out_proj.bias = out_proj_bias

            # Set the k and v biases if used
            if self.add_bias_kv:
                self.k_proj.bias = bias_k
                self.v_proj.bias = bias_v


class VisionTransformerEnsemble(nn.Module):
    """
    A class for a vision transformer ensemble
    """

    def __init__(
            self,
            n_members: int,
            n_classes: int,
            config: str,
            patch_size: int,
            pretrained: bool = True,
            weight_type: str = None,
            perturb_scale: float = None,
            max_perturb_layer: int = None,
            init_head: Init_Head = Init_Head.DEFAULT,
            init_settings: dict = None
    ):
        """
        Initialize the Vision Transformer Ensemble
        Parameters
        ----------
        n_members : int
            The number of ensemble members
        n_classes : int
            The number of classes for the classification task
        config : str
            The configuration of Vision Transformer to use
            One of {"base", "large", "huge"}
        patch_size : int
            The size of the patches
            One of
            {
                "base" : (16, 32),
                "large" : (16, 32),
                "huge": 14
            }
            NOTE: Smaller patch size means higher computational cost
        pretrained : bool, optional
            Whether to use a pretrained model, by default True
        weight_type : str, optional
            The weight type that should be used.
            If pretrained is True and weight_type is None, the default weights are used.
            Please refer to the torchvision documentation for available weights.
            https://pytorch.org/vision/main/models/vision_transformer.html
        perturb_scale : float, optional
            The scale of the weight perturbation. This is a factor that is multiplied with the standard deviation of
            the respective weight matrices. If None, no perturbation is applied. By default None
        max_perturb_layer : int, optional
            The maximum number of layers that should be perturbed. If None, all layers are perturbed. By default None
        init_head : Init_Head, optional
            The type of initialization to use for the head, by default Init_Head.DEFAULT
        init_settings : dict, optional
            Settings for the initialization method, by default None
        """

        super(VisionTransformerEnsemble, self).__init__()

        self.n_members = n_members

        # Create the list of ensemble members
        self.vit_models = [VisionTransformer(n_classes, config, patch_size, pretrained, weight_type,
                                             custom_attention=False, init_head=init_head,
                                             init_settings=init_settings).to(DEVICE)
                           for _ in range(self.n_members)]

        # Perturb the weights
        apply_to_list = ["in_proj", "out_proj", "mlp"]  # List of weight matrices to apply perturbation to
        # If not perturbation scale is None or 0 do not perturb the weights
        if perturb_scale is not None and perturb_scale != 0:
            # Get number of encoder layers
            num_layers = len(list(self.vit_models[0].model.encoder.layers))
            # If max_perturb_layer is None, perturb all layers
            if max_perturb_layer is None:
                max_perturb_layer = num_layers
            # If max_perturb_layer is 0, do not perturb any layers
            if max_perturb_layer != 0:
                # Perturb the weights
                for vit_model in self.vit_models:
                    # Execute for each encoder layer
                    for i, layer in enumerate(reversed(list(vit_model.model.encoder.layers))):
                        # Limit to the first max_perturb_layer layers
                        if i >= num_layers - max_perturb_layer:
                            break
                        # Apply to the specified weight matrices only if they are trainable
                        for name, param in layer.named_parameters():
                            if any([param_name in name for param_name in apply_to_list]):
                                if param.requires_grad:
                                    param_std = torch.std(param)
                                    param.data += torch.randn_like(param) * perturb_scale * param_std

    # DEPRECATED: Due to an issue with the Torchvision ViT model this is not used
    def _functional_call(
            self,
            x: Tensor,
            params: Dict[str, Tensor],
            buffers: Dict[str, Tensor],
    ) -> callable:
        """
        Function to call the LoRA models per member with their own parameters and buffers
        as well as their own input.

        Parameters
        ----------
        x : Tensor
            The input tensor
        params : Dict[str, Tensor]
            The parameters of the LoRA models
        buffers : Dict[str, Tensor]
            The buffers of the LoRA models

        Returns
        -------
        callable
            The functional call for the mapping of values to LoRA Models
        """

        raise DeprecationWarning("Due to an issue with the Torchvision ViT model this is not used")

        return functional_call(self.base_model, (params, buffers), (x,))

    def forward(self, x: Tensor) -> Tensor:

        out = [model(x) for model in self.vit_models]
        out = torch.stack(out)

        return out

    def set_params(self, model_state_list: List[Tensor]) -> None:
        """
        Set the parameters of the ensemble members

        Parameters
        ----------
        model_state_list : List[Tensor]
            The parameters to set
        """

        param_index = 0
        for member in self.vit_models:
            length_model_in_list = int(len(model_state_list) / len(self.vit_models))
            model_params = model_state_list[param_index:param_index + length_model_in_list]
            count = 0
            for p in member.parameters():
                p.data = model_params[count]
                count += 1
            param_index += length_model_in_list

        #raise NotImplementedError("This function is not implemented yet")

        #model_length = len(model_state_list) // self.n_members
        #for i, model in enumerate(self.vit_models):
        #    for j, param in enumerate(model.parameters()):
        #        param = model_state_list[i * model_length + j]
        #        pass




def replace_with_custom_attention(model):
    for name, module in model.named_modules():
        if name.endswith("self_attention") and not isinstance(module, MultiHeadAttention):
            if module.in_proj_weight is not None:
                in_proj_weight = module.in_proj_weight
                q_proj_weight = k_proj_weight = v_proj_weight = None
            else:
                in_proj_weight = None
                q_proj_weight = module.q_proj_weight
                k_proj_weight = module.q_proj_weight
                v_proj_weight = module.v_proj_weight
            out_proj_weight = module.out_proj.weight
            
            bias = False
            in_proj_bias = out_proj_bias = None
            if module.in_proj_bias is not None:
                bias = True
                in_proj_bias = module.in_proj_bias
                out_proj_bias = module.out_proj.bias
            
            add_bias_kv = False
            bias_k = bias_v = None
            if module.bias_k is not None and module.bias_v is not None:
                add_bias_kv = True
                bias_k, bias_v = module.bias_k, module.bias_v
                
            multihead = MultiHeadAttention(embed_dim=module.embed_dim, num_head=module.num_heads,
                                           dropout=module.dropout, bias=bias, add_bias_kv=add_bias_kv,
                                           kdim=module.kdim, vdim=module.vdim,
                                           batch_first=module.batch_first)
                                           
            multihead.set_loaded_weights(out_proj_weight=out_proj_weight, qkv_same_dim=True,
                                         in_proj_weight=in_proj_weight, q_proj_weight=q_proj_weight,
                                         k_proj_weight=k_proj_weight, v_proj_weight=v_proj_weight,
                                         in_proj_bias=in_proj_bias, out_proj_bias=out_proj_bias,
                                         bias_k=bias_k, bias_v=bias_v)
            
            parent_module_name = name.rsplit(".", 1)[0]
            parent_module = model
            if parent_module_name:
                for part in parent_module_name.split("."):
                    parent_module = getattr(parent_module, part)
            setattr(parent_module, "self_attention", multihead)

import copy, math
import torchvision.models as tvm
from torchvision.models import ViT_B_32_Weights
from torch.func import stack_module_state, functional_call
from torch import vmap

# ------- ViT-B/32 backbone -------
def build_vit(n_classes, pretrained=True):
    w = ViT_B_32_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.vit_b_32(weights=w)
    m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    replace_with_custom_attention(m)
    return m

# ------- LoRA layer (mirrors models/lora.py) -------
class LoRA(nn.Module):
    def __init__(self, w, rank, dim, out_dim=None, gain=1.0):
        super().__init__()
        out_dim = out_dim or dim
        self.w   = w
        self.w_a = nn.Linear(dim, rank, bias=False)
        self.w_b = nn.Linear(rank, out_dim, bias=False)
        nn.init.xavier_uniform_(self.w_a.weight, gain=gain)
        nn.init.zeros_(self.w_b.weight)
    def forward(self, x):
        return self.w(x) + self.w_b(self.w_a(x))

# ------- EnsembleLoRA (vectorised via vmap) -------
class EnsembleLoRA(nn.Module):
    """Mirrors models/lora.py::EnsembleLoRA."""
    def __init__(self, w, rank, dim, n_members, out_dim=None, gain=1.0):
        super().__init__()
        out_dim = out_dim or dim
        self.out_dim   = out_dim
        self.n_members = n_members
        loras = [LoRA(w, rank, dim, out_dim, gain).to(DEVICE) for _ in range(n_members)]
        self.params, self.buffers = stack_module_state(loras)
        self.base = copy.deepcopy(loras[0]).to('meta')
        for p in self.base.parameters(): p.requires_grad = False

    def _fcall(self, x, params, buffers):
        return functional_call(self.base, (params, buffers), x)

    def forward(self, x):
        seq, bm, d = x.shape
        b  = bm // self.n_members
        xi = x.view(seq, b, self.n_members, d).movedim(2, 0)  # (M,seq,b,d)
        out = vmap(self._fcall)(xi, self.params, self.buffers)  # (M,seq,b,d_out)
        return out.movedim(0, 2).contiguous().view(seq, -1, self.out_dim)

# ------- EnsembleHead -------
class EnsembleHead(nn.Module):
    """Mirrors models/vision_transformer.py::EnsembleHead."""
    def __init__(self, in_feat, n_classes, n_members):
        super().__init__()
        self.n_members, self.n_classes, self.in_feat = n_members, n_classes, in_feat
        heads = [nn.Linear(in_feat, n_classes).to(DEVICE) for _ in range(n_members)]
        self.params, self.buffers = stack_module_state(heads)
        self.base = copy.deepcopy(heads[0]).to('meta')
        for p in self.base.parameters(): p.requires_grad = False

    def _fcall(self, x, params, buffers):
        return functional_call(self.base, (params, buffers), x)

    def forward(self, x):
        b  = x.shape[0] // self.n_members
        xi = x.view(b, self.n_members, self.in_feat).movedim(1, 0)  # (M,b,d)
        out = vmap(self._fcall)(xi, self.params, self.buffers)        # (M,b,C)
        return out.movedim(0, 1).contiguous().view(-1, self.n_classes)

print('Core model building blocks defined.')
# ------- LoRAEnsemble (mirrors models/lora_ensemble.py) -------
class LoRAEnsemble(nn.Module):
    """Shared ViT backbone + per-member LoRA adapters."""
    def __init__(self, n_classes, n_members, rank=4, gain=10.0, lora_type='qkvo'):
        super().__init__()
        vit = build_vit(n_classes)
        vit.heads.head = EnsembleHead(vit.heads.head.in_features, n_classes, n_members)
        self.vit, self.n_members = vit, n_members
        # Freeze all backbone weights
        for p in self.vit.parameters(): p.requires_grad = False
        # Inject EnsembleLoRA into each encoder layer
        for layer in self.vit.encoder.layers:
            sa  = layer.self_attention
            d   = sa.embed_dim
            if 'q' in lora_type: sa.q_proj   = EnsembleLoRA(sa.q_proj,   rank, d,      n_members, gain=gain)
            if 'k' in lora_type: sa.k_proj   = EnsembleLoRA(sa.k_proj,   rank, sa.kdim, n_members, gain=gain)
            if 'v' in lora_type: sa.v_proj   = EnsembleLoRA(sa.v_proj,   rank, sa.vdim, n_members, gain=gain)
            if 'o' in lora_type: sa.out_proj = EnsembleLoRA(sa.out_proj, rank, d,      n_members, gain=gain)

    def forward(self, x):
        x   = x.repeat_interleave(self.n_members, dim=0)
        out = self.vit(x)
        return out.view(out.shape[0]//self.n_members, self.n_members, -1).permute(1,0,2)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

# ------- ExplicitEnsemble (Deep Ensemble) -------
class ExplicitEnsemble(nn.Module):
    """N independently trained ViT-B/32 models."""
    def __init__(self, n_classes, n_members):
        super().__init__()
        self.vit_models = nn.ModuleList([build_vit(n_classes) for _ in range(n_members)])
        self.n_members  = n_members

    def forward(self, x):
        return torch.stack([m(x) for m in self.vit_models], dim=0)  # (M,B,C)

    def trainable_parameters(self): return list(self.parameters())

print('All model classes defined.')
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score

class ECELoss(nn.Module):
    """Expected Calibration Error. Mirrors utils_uncertainty.py::_ECELoss."""
    def __init__(self, n_bins=10):
        super().__init__()
        b = torch.linspace(0, 1, n_bins+1)
        self.lo, self.hi = b[:-1], b[1:]
    def forward(self, logits, labels):
        sm   = F.softmax(logits, dim=1)
        conf, pred = sm.max(dim=1)
        acc  = pred.eq(labels)
        ece  = torch.zeros(1, device=logits.device)
        for lo, hi in zip(self.lo, self.hi):
            mask = conf.gt(lo.item()) & conf.le(hi.item())
            if mask.float().mean() > 0:
                ece += mask.float().mean() * (conf[mask].mean() - acc[mask].float().mean()).abs()
        return ece.item()

def compute_metrics(preds, labels, logits_mean):
    ece = ECELoss()(logits_mean.cpu(), torch.from_numpy(labels).long())
    return dict(
        acc=(preds==labels).mean(),
        f1=f1_score(labels,preds,average='macro',zero_division=0),
        precision=precision_score(labels,preds,average='macro',zero_division=0),
        recall=recall_score(labels,preds,average='macro',zero_division=0),
        ece=ece
    )

def ensemble_disagreement(out):
    """Mean pairwise KL divergence (M,B,C)."""
    M  = out.shape[0]
    pr = torch.softmax(out, dim=-1)
    lg = torch.log(pr + 1e-9)
    total, cnt = 0.0, 0
    for i in range(M):
        for j in range(i+1, M):
            total += (pr[i]*(lg[i]-lg[j])).sum(dim=-1).mean().item()
            cnt   += 1
    return total / max(cnt, 1)

print('Evaluation utilities defined.')
from torch.optim.lr_scheduler import LambdaLR

def cosine_warmup_schedule(optimizer, steps_warmup, steps_total, cycles=0.5):
    """Mirrors model_training_evaluation/scheduler.py::Cosine_Schedule."""
    def lr_lambda(step):
        if step < steps_warmup:
            return float(step) / float(max(1.0, steps_warmup))
        progress = float(step - steps_warmup) / float(max(1, steps_total - steps_warmup))
        return max(0.0, 0.5*(1.0 + math.cos(math.pi*cycles*2.0*progress)))
    return LambdaLR(optimizer, lr_lambda)

print('Scheduler defined.')
import time
from tqdm.auto import tqdm

def train_and_evaluate(model, exp_name, n_members, train_loader, val_loader, criterion, cfg=CFG):
    """Full training loop — mirrors model_training_evaluation/train_evaluate.py."""

    # Wrap for DataParallel (2 GPUs)
    if N_GPUS > 1:
        print(f'DataParallel on {N_GPUS} GPUs')
        model = nn.DataParallel(model)
    model = model.to(DEVICE)

    raw = model.module if isinstance(model, nn.DataParallel) else model
    trainable = raw.trainable_parameters()
    print(f'[{exp_name}] trainable params: {sum(p.numel() for p in trainable):,}')

    optimizer = torch.optim.AdamW(trainable, lr=cfg['learning_rate'],
                                   betas=cfg['adam_betas'], weight_decay=cfg['weight_decay'])
    scheduler = cosine_warmup_schedule(optimizer, cfg['steps_lr_warmup'], cfg['max_steps'])
    scaler    = torch.cuda.amp.GradScaler(enabled=cfg['use_amp'])
    val_nll   = nn.NLLLoss(weight=criterion.weight)

    history = {k: [] for k in ['train_loss','val_loss','val_acc','val_f1','val_ece','disagreement']}
    step, done = 0, False

    for epoch in range(cfg['max_epochs']):
        if done: break

        # ---------- TRAIN ----------
        model.train()
        ep_loss, t0 = 0.0, time.time()

        with tqdm(enumerate(train_loader), total=len(train_loader),
                  desc=f'[{exp_name}] E{epoch+1}', leave=False) as pbar:
            for bi, (x, y) in pbar:
                optimizer.zero_grad()
                x = x.to(DEVICE, non_blocking=True)

                with torch.autocast('cuda', torch.float16, enabled=cfg['use_amp']):
                    out  = model(x)                                   # (M,B,C)
                    flat = out.permute(1,0,2).contiguous().view(-1, cfg['num_classes'])  # (B*M,C)
                    y_r  = y.repeat(n_members).to(DEVICE, non_blocking=True)
                    loss = criterion(flat, y_r)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg['gradient_clip'])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                step += 1
                ep_loss += loss.item()
                pbar.set_postfix(loss=f'{loss.item():.4f}', step=step)
                if step >= cfg['max_steps']:
                    done = True; break

        avg_train = ep_loss / max(len(train_loader), 1)

        # ---------- EVALUATE ----------
        model.eval()
        v_loss, preds_, labels_, logits_ = 0.0, [], [], []
        disagree_total = 0.0

        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v = x_v.to(DEVICE, non_blocking=True)
                y_v = y_v.to(DEVICE, non_blocking=True)
                with torch.autocast('cuda', torch.float16, enabled=cfg['use_amp']):
                    out_v = model(x_v)            # (M,B,C)
                out_v  = out_v.float()
                sm_v   = torch.softmax(out_v, dim=2).mean(dim=0)   # (B,C)
                log_v  = torch.log(sm_v + 1e-9)
                mean_v = out_v.mean(dim=0)                          # (B,C)
                v_loss += val_nll(log_v, y_v).item()
                preds_.append(sm_v.argmax(1).cpu().numpy())
                labels_.append(y_v.cpu().numpy())
                logits_.append(mean_v.cpu())
                if n_members > 1:
                    disagree_total += ensemble_disagreement(out_v)

        preds  = np.concatenate(preds_)
        labels = np.concatenate(labels_)
        logits = torch.cat(logits_, dim=0)
        m      = compute_metrics(preds, labels, logits)
        avg_vl = v_loss / max(len(val_loader), 1)
        avg_dg = disagree_total / max(len(val_loader), 1)

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_vl)
        history['val_acc'].append(m['acc'])
        history['val_f1'].append(m['f1'])
        history['val_ece'].append(m['ece'])
        history['disagreement'].append(avg_dg)

        print(f"[{exp_name}] E{epoch+1:3d} step={step:6d} "
              f"train={avg_train:.4f} val={avg_vl:.4f} "
              f"acc={m['acc']:.4f} f1={m['f1']:.4f} "
              f"ece={m['ece']:.4f} dg={avg_dg:.4f} "
              f"({time.time()-t0:.0f}s)")

    # Save
    torch.save(raw.state_dict(), MODEL_DIR/f'{exp_name}.pt')
    pd.DataFrame(history).to_csv(STATS_DIR/f'{exp_name}_stats.csv', index=False)
    print(f'Saved → {MODEL_DIR/exp_name}.pt')
    return history

print('Training loop defined.')
# ---- Control flags ----
QUICK_TEST    = False  # True → 2 epochs / 100 steps (debug)
RUN_LORA      = True
RUN_EXPLICIT  = False  # Very slow — needs high VRAM for M>2
MEMBER_COUNTS = [1, 2, 3, 4, 5]

if QUICK_TEST:
    CFG['max_epochs'], CFG['max_steps'] = 2, 100
    print('QUICK_TEST: 2 epochs / 100 steps')

all_results = {}

# ============================================================
# 10a. LoRA-Former
# ============================================================
if RUN_LORA:
    print('\n' + '='*60 + '\nLoRA ENSEMBLE\n' + '='*60)
    for M in MEMBER_COUNTS:
        seed_everything(CFG['random_seed'])
        name  = f'HAM10000_LoRA_{M}'
        model = LoRAEnsemble(CFG['num_classes'], M,
                             rank=CFG['lora_rank'], gain=CFG['xavier_gain'])
        all_results[name] = train_and_evaluate(model, name, M, train_loader, val_loader, criterion)
        torch.cuda.empty_cache()
# ============================================================
# 10b. Explicit (Deep) Ensemble
# ============================================================
if RUN_EXPLICIT:
    print('\n' + '='*60 + '\nEXPLICIT ENSEMBLE\n' + '='*60)
    for M in MEMBER_COUNTS:
        seed_everything(CFG['random_seed'])
        name  = f'HAM10000_Explicit_{M}'
        model = ExplicitEnsemble(CFG['num_classes'], M)
        all_results[name] = train_and_evaluate(model, name, M, train_loader, val_loader, criterion)
        torch.cuda.empty_cache()
# Summary table
rows = []
for name, h in all_results.items():
    rows.append(dict(experiment=name,
                     best_acc=max(h['val_acc']),
                     best_f1=max(h['val_f1']),
                     final_ece=h['val_ece'][-1],
                     final_disagreement=h['disagreement'][-1]))
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(STATS_DIR/'HAM10000_summary.csv', index=False)
# Training curves
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('HAM10000 — LoRA & Explicit Ensemble Training Curves', fontsize=13, fontweight='bold')
METRICS = [('val_acc','Val Accuracy'),('val_f1','Val F1-macro'),
           ('val_ece','ECE (↓)'),('train_loss','Train Loss')]
colors  = plt.cm.tab10.colors
for ax, (mk, title) in zip(axes.flat, METRICS):
    for i,(name,h) in enumerate(all_results.items()):
        ax.plot(h[mk], label=name, color=colors[i%10], lw=1.5)
    ax.set_title(title); ax.set_xlabel('Epoch')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(PLOT_DIR/'training_curves.png', dpi=150)
plt.show()
# Accuracy vs. members
model_accs = {}
for name, h in all_results.items():
    for mtype in ('LoRA','Explicit'):
        if mtype in name:
            model_accs.setdefault(mtype, []).append(max(h['val_acc']))

fig, ax = plt.subplots(figsize=(8,5))
x = np.arange(len(MEMBER_COUNTS)); w = 0.25
for i,(mtype,accs) in enumerate(model_accs.items()):
    ax.bar(x[:len(accs)]+i*w, accs, w, label=mtype, alpha=0.85)
ax.set_xlabel('# Ensemble members'); ax.set_ylabel('Best Val Accuracy')
ax.set_title('HAM10000 — Accuracy vs. Ensemble Size')
ax.set_xticks(x+w/2 if len(model_accs) == 2 else x+w)
ax.set_xticklabels(MEMBER_COUNTS)
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig(PLOT_DIR/'accuracy_vs_members.png', dpi=150)
plt.show()
# GPU memory
for i in range(N_GPUS):
    t = torch.cuda.get_device_properties(i).total_memory/1e9
    r = torch.cuda.memory_reserved(i)/1e9
    a = torch.cuda.memory_allocated(i)/1e9
    print(f'GPU {i}: total={t:.1f}GB reserved={r:.1f}GB allocated={a:.1f}GB free={t-r:.1f}GB')
print('\nOutputs at:', OUTPUT_DIR)
RANK_SWEEP = False  # Set True to run
if RANK_SWEEP:
    for r in [1, 2, 4, 8, 16, 32]:
        seed_everything(CFG['random_seed'])
        name  = f'HAM10000_LoRA_rank{r}'
        model = LoRAEnsemble(CFG['num_classes'], 5, rank=r, gain=CFG['xavier_gain'])
        all_results[name] = train_and_evaluate(model, name, 5, train_loader, val_loader, criterion)
        torch.cuda.empty_cache()