import torch.nn as nn
import torch
import torch.nn.functional as F
import scipy.signal as signal
# from utils import *


class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, doWeightNorm = True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm: 
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)


class Conv2dWithAbs(nn.Conv2d):

    def __init__(self, *args, doWeightNorm = True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithAbs, self).__init__(*args, **kwargs)

    def forward(self, x):
        
        if self.doWeightNorm: 
            # self.weight.data = torch.renorm(
            #     self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            # )

            self.weight.data = torch.abs(
                self.weight.data
            )
        return super(Conv2dWithAbs, self).forward(x)


class Brain_Visual_Encoder_EEG(nn.Module):
    def __init__(self, channels=63, proj_dim=1152, temporal_len=250,
                 fusion_mode='static', lambda_dyn=1.0,
                 dyn_proj_dim=64, dyn_embed_dim=16, dyn_hidden=32,
                 n_default=4, max_freq_views=50):

        super(Brain_Visual_Encoder_EEG, self).__init__()

        if fusion_mode not in ('static', 'dyn_indep', 'dyn_ctx'):
            raise ValueError(
                "fusion_mode must be one of: static, dyn_indep, dyn_ctx; got {!r}".format(fusion_mode)
            )

        self.temporal_len   = temporal_len
        self.embed_channels = channels
        self.embed_dim      = 200
        self.proj_dim       = proj_dim
        self.fusion_mode    = fusion_mode
        self.lambda_dyn     = float(lambda_dyn)
        self.n_default      = n_default
        self.dyn_proj_dim   = dyn_proj_dim
        self.dyn_embed_dim  = dyn_embed_dim

        self.eeg_encoder = nn.Sequential(
            nn.Linear(self.temporal_len,self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(self.embed_dim,   self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.65),
        )

        self.spatial_conv = Conv2dWithAbs(1,25,kernel_size=(channels,1),bias=False)
        self.bn = nn.BatchNorm2d(25)
    

        self.img_adapter = nn.Sequential(
            # nn.ELU(),
            nn.Linear(proj_dim,768),
            nn.ELU(),
            nn.Dropout(0.85),
            nn.Linear(768,proj_dim),
        )

        self.eeg_adapter = nn.Sequential(
            nn.Linear(25*self.embed_dim,proj_dim),
        )

        self.learned_scale = nn.Parameter(torch.rand([1,50,proj_dim]),requires_grad = True)
        self.default_feature = nn.Parameter(torch.zeros([1,n_default,proj_dim]),requires_grad = True)
        self.softplus      = nn.Softplus()

        # D2: shared P / e / MLP for dyn_indep and dyn_ctx; only context input differs.
        # Isolate dyn-module init RNG so later train ops match Static's post-init stream.
        if fusion_mode in ('dyn_indep', 'dyn_ctx'):
            cpu_rng = torch.get_rng_state()
            cuda_rngs = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            self.freq_proj = nn.Linear(proj_dim, dyn_proj_dim)
            self.freq_embed = nn.Embedding(max_freq_views, dyn_embed_dim)
            gate_in = dyn_proj_dim + dyn_proj_dim + dyn_embed_dim  # z_i ; c ; e_i
            self.freq_gate = nn.Sequential(
                nn.Linear(gate_in, dyn_hidden),
                nn.GELU(),
                nn.Linear(dyn_hidden, 1),
            )
            nn.init.zeros_(self.freq_gate[-1].weight)
            nn.init.zeros_(self.freq_gate[-1].bias)
            torch.set_rng_state(cpu_rng)
            if cuda_rngs is not None:
                torch.cuda.set_rng_state_all(cuda_rngs)


    def _dynamic_delta(self, imgs):
        """Per-view dynamic residual Delta: B x N x 1 (defaults not included)."""
        B, N, _ = imgs.shape
        z = self.freq_proj(imgs)  # B, N, dyn_proj_dim
        if self.fusion_mode == 'dyn_ctx':
            c = z.mean(dim=1, keepdim=True).expand(-1, N, -1)
        else:
            c = torch.zeros_like(z)
        e = self.freq_embed.weight[:N].unsqueeze(0).expand(B, -1, -1)
        h = torch.cat([z, c, e], dim=-1)
        return self.freq_gate(h)

    def get_image_feature(self, imgs, return_weights=False):
        """
        imgs: B x N x D frequency-view features (N typically 12).
        Always concatenates n_default learnable default features before Softmax fusion.
        """
        B, N, D = imgs.shape
        imgs_full = torch.cat([imgs, self.default_feature.expand(B, -1, -1)], 1)
        n_full = imgs_full.shape[1]
        S = self.learned_scale[:, :n_full]  # 1, N+4, D

        delta = None
        if self.fusion_mode != 'static':
            delta = self._dynamic_delta(imgs)  # B, N, 1
            delta_full = F.pad(delta, (0, 0, 0, self.n_default))  # B, N+4, 1 ; defaults get 0
            logits = S + self.lambda_dyn * delta_full
        else:
            logits = S

        rates = torch.softmax(logits, dim=-2)
        img = torch.sum(imgs_full * rates, 1)
        img = self.img_adapter(img)

        if return_weights:
            info = {
                'rates': rates,          # B, N+4, D
                'delta': delta,          # B, N, 1 or None
                'n_views': N,
                'n_default': self.n_default,
            }
            return img, info
        return img


    def forward(self, x):
        x = self.spatial_conv(x[:,None])
        x = self.bn(x)

        x = self.eeg_encoder(x)
        x = self.eeg_adapter(x.flatten(1))

        return x

    
class Brain_Visual_Encoder_MEG(nn.Module):
    def __init__(self,channels = 63,proj_dim = 1152,temporal_len = 250):
        super(Brain_Visual_Encoder_MEG, self).__init__()

        self.temporal_len   = temporal_len
        self.embed_channels = channels
        self.embed_dim      = 150

        self.eeg_encoder = nn.Sequential(
            nn.Linear(self.temporal_len,self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(self.embed_dim,self.embed_dim),
            nn.ELU(),
            nn.Dropout(0.65),
        )

        self.spatial_conv = nn.Conv2d(1,50,kernel_size=(channels,1),bias=False)

        self.eeg_adapter = nn.Sequential(
            nn.Linear(50*self.embed_dim,proj_dim),
        )

        self.img_adapter = nn.Sequential(
            #nn.SiLU(),
            # nn.ELU(),
            nn.Linear(proj_dim,1024),
            nn.Dropout(0.85),
            #nn.SiLU(),
            nn.ELU(),
            nn.Linear(1024,proj_dim),
        )

        self.learned_scale = nn.Parameter(torch.rand([1,50,proj_dim]),requires_grad = True)
        self.default_feature = nn.Parameter(torch.zeros([1,3,proj_dim]),requires_grad = True)

    def get_image_feature(self,imgs):
        imgs = torch.cat([imgs,self.default_feature.expand(imgs.shape[0],-1,-1)],1)
        rates = torch.softmax(self.learned_scale[:,:imgs.shape[1]],-2)
        img  = torch.sum(imgs * rates,1)
        img = self.img_adapter(img)
        return img

    def forward(self, x):
        x = self.spatial_conv(x[:,None])
        x = self.eeg_encoder(x)
        x = self.eeg_adapter(x.flatten(1))


        return x




if __name__ == "__main__":

    torch.manual_seed(0)
    B, N, D = 4, 12, 1024
    imgs = torch.rand(B, N, D)

    static = Brain_Visual_Encoder_EEG(17, D, fusion_mode='static')
    dyn = Brain_Visual_Encoder_EEG(17, D, fusion_mode='dyn_ctx', lambda_dyn=1.0)
    # copy shared static params so init equivalence is meaningful
    dyn.learned_scale.data.copy_(static.learned_scale.data)
    dyn.default_feature.data.copy_(static.default_feature.data)
    dyn.img_adapter.load_state_dict(static.img_adapter.state_dict())

    static.eval()
    dyn.eval()
    with torch.no_grad():
        y_s = static.get_image_feature(imgs)
        y_d, info = dyn.get_image_feature(imgs, return_weights=True)
        max_diff = (y_s - y_d).abs().max().item()
        delta_max = info['delta'].abs().max().item()
    print('init equivalence max|y_s-y_d|={:.3e}  max|delta|={:.3e}'.format(max_diff, delta_max))
    assert delta_max == 0.0
    assert max_diff < 1e-6

    x = torch.rand(3,17,250)
    net = Brain_Visual_Encoder_MEG(17,1024)
    y = net(x)
    print(y.shape)
