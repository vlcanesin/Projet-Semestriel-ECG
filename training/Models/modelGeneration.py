import torch
import torch.nn as nn
import torch.nn.functional as F

""" 
class to create some VGG with potential residual link : 
    The class aim at creating those model through hyperparameter 
    those model will be build with some repetition of conv1D, MaxPooling and BatchNorm layers 
    hyperparameter are : 
        - depth (int) : the amount of blocks repititon 
        - block_depth (int) : the amount of repetition of Conv1D, MaxPool and BatchNorm layers 
        - initial_kernel_amount (int) : the amount of kernel at the begining for the first conv of a block 
        - growing factor (float) : the way the amount of kernel will augment for each depth of a block 
        - mlp_widths ([int]) : the widths of the MLP decision head 
        - residual (bool) : if there are some residual link in between blocks 

            | Hyperparam            | Limite safe approximative |
            | --------------------- | ------------------------- |
            | depth                 | 3–4                       |
            | block_depth           | 3–5                       |
            | initial_kernel_amount | 32–64                     |
            | growing_factor        | 1.5–2.0                   |
            | attention heads       | 4–8                       |

            Just to avoid too big models
            depth * block_depth should be <= 12

"""
class VGG_RNN(nn.Module):
    def __init__(self,
                 input_channels,
                 num_classes,
                 seq_len,
                 depth=5,
                 block_depth=3,
                 initial_kernel_amount=32,
                 growing_factor=2.0,
                 mlp_widths=[512, 256],
                 residual=True,
                 attention_head=None,
                 limit = 1e7
    ):
        super().__init__()

        self.depth = depth
        self.block_depth = block_depth
        self.initial_kernel_amount = initial_kernel_amount
        self.growing_factor = growing_factor
        self.residual = residual
        self.attention_head = attention_head

        self.blocks = nn.ModuleList()
        self.reprojections = nn.ModuleList()
        self.limit = limit
        in_channels = input_channels
        in_length = seq_len

        # === BUILD BLOCKS ===
        for d in range(depth):
            block_layers = nn.ModuleList()
            c = initial_kernel_amount

            # première conv du bloc
            block_layers.append(nn.Conv1d(in_channels, c, kernel_size=3, padding=1))
            block_layers.append(nn.BatchNorm1d(c))
            block_layers.append(nn.ReLU(inplace=True))
            block_layers.append(nn.MaxPool1d(2))

            current_c = c
            current_l = in_length // 2

            for b in range(1, block_depth):
                next_c = int(current_c * growing_factor)
                block_layers.append(nn.Conv1d(current_c, next_c, kernel_size=3, padding=1))
                block_layers.append(nn.BatchNorm1d(next_c))
                block_layers.append(nn.ReLU(inplace=True))
                block_layers.append(nn.MaxPool1d(2))
                current_c = next_c
                current_l = current_l // 2

            self.blocks.append(block_layers)

            # --- concat channels + conv1x1 pour reproject ---
            next_c = initial_kernel_amount
            self.reprojections.append(
                nn.Conv1d(current_c + in_channels, next_c, kernel_size=1)
            )

            # update pour le bloc suivant
            in_channels = next_c
            in_length = current_l

        # === CALCUL AUTOMATIQUE TAILLE MLP ===
        dummy = torch.zeros(1, input_channels, seq_len)
        out = dummy
        for block, reproject in zip(self.blocks, self.reprojections):
            residual = out
            for layer in block:
                out = layer(out)
            # concat skip avec alignement temporel
            L_out = out.size(-1)
            L_res = residual.size(-1)
            if L_res != L_out:
                residual_aligned = F.interpolate(residual, size=L_out, mode='linear', align_corners=False if L_res>1 and L_out>1 else None)
            else:
                residual_aligned = residual
            concat = torch.cat([out, residual_aligned], dim=1)
            out = reproject(concat)

        # attention
        if attention_head is not None:
            out = out.permute(0, 2, 1)  # (B, C, L) -> (B, L, C)
            out = attention_head(out, out, out)[0]  # self-attention
            out = out.permute(0, 2, 1)  # back to (B, C, L)

        mlp_input_dim = out.flatten(start_dim=1).shape[1]

        # === FINAL MLP ===
        prev = mlp_input_dim
        mlp = []
        for width in mlp_widths:
            mlp.append(nn.Linear(prev, width))
            mlp.append(nn.ReLU(inplace=True))
            prev = width
        mlp.append(nn.Linear(prev, num_classes))
        self.decision_head = nn.Sequential(*mlp)

        if self.get_num_parameters() > self.limit:
            print(f"Warning: The model has more than {self.limit} parameters ({self.get_num_parameters()})")


    def forward(self, x):
        B = x.size(0)
        out = x

        for block, reproject in zip(self.blocks, self.reprojections):
            residual = out
            # CNN forward
            for layer in block:
                out = layer(out)
            # concat skip avec alignement temporel
            L_out = out.size(-1)
            L_res = residual.size(-1)
            if L_res != L_out:
                residual_aligned = F.interpolate(residual, size=L_out, mode='linear', align_corners=False if L_res>1 and L_out>1 else None)
            else:
                residual_aligned = residual
            concat = torch.cat([out, residual_aligned], dim=1)
            out = reproject(concat)

        # attention
        if self.attention_head is not None:
            out = out.permute(0, 2, 1)  # (B, C, L) -> (B, L, C)
            out = self.attention_head(out, out, out)[0]  # self-attention
            out = out.permute(0, 2, 1)  # back to (B, C, L)

        # final classifier
        out = out.flatten(start_dim=1)
        out = self.decision_head(out)
        return out

        if self.attention_head is not None:
            out = out.permute(0, 2, 1)  # (B, C, L) -> (B, L, C)
            out = self.attention_head(out, out, out)[0]  # self-attention
            out = out.permute(0, 2, 1)  # back to (B, C, L)

        embedding_size = out.flatten(start_dim=1).shape[1]
        return embedding_size

    def get_num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Exemple avec attention head
    attn = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
    model = VGG_RNN(input_channels=1, num_classes=2, seq_len=5000, depth=4, block_depth=3,
                    attention_head=attn)
    print(model)
    x = torch.randn(32, 1, 5000)
    y = model(x)
    print(y.shape)  # [32, 2]
