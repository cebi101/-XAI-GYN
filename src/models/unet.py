import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        import torch.nn.functional as F
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """
    Standart U-Net Mimarisi (Medikal Görüntü Segmentasyonu İçin)
    n_channels: Girdi kanal sayısı (RGB için 3, Grayscale için 1)
    n_classes : Çıktı sınıf sayısı (XAI-GYN: 3 -> arka plan / sitoplazma / çekirdek)
    base      : İlk katmandaki kanal sayısı (64 = özgün U-Net; 32 daha hafif ve hızlı)
    """
    def __init__(self, n_channels=3, n_classes=1, bilinear=False, base=64):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.base = base
        b = base

        self.inc = DoubleConv(n_channels, b)
        self.down1 = Down(b, 2 * b)
        self.down2 = Down(2 * b, 4 * b)
        self.down3 = Down(4 * b, 8 * b)
        factor = 2 if bilinear else 1
        self.down4 = Down(8 * b, 16 * b // factor)

        self.up1 = Up(16 * b, 8 * b // factor, bilinear)
        self.up2 = Up(8 * b, 4 * b // factor, bilinear)
        self.up3 = Up(4 * b, 2 * b // factor, bilinear)
        self.up4 = Up(2 * b, b, bilinear)

        self.outc = OutConv(b, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        return logits

def get_unet_model(device='cpu', pretrained_path=None):
    """
    U-Net'i kurar; pretrained_path verilirse ağırlıkları yükler.
    Checkpoint biçimi (src/segmentation.py): {"model_state", "n_classes", "base", "size"}.
    Dosya yoksa FileNotFoundError fırlatılır (rastgele ağırlıkla sessizce devam edilmez).
    """
    if pretrained_path is None:
        model = UNet(n_channels=3, n_classes=3, base=32, bilinear=True)
    else:
        ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            model = UNet(n_channels=3, n_classes=ckpt.get("n_classes", 3), base=ckpt.get("base", 32),
                         bilinear=ckpt.get("bilinear", True))   # src/segmentation.py bilinear=True ile eğitir
            state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state"].items()}
            model.load_state_dict(state)
            model.meta = {k: v for k, v in ckpt.items() if k != "model_state"}
        else:   # eski biçim: düz state_dict
            model = UNet(n_channels=3, n_classes=1)
            model.load_state_dict(ckpt)
        print(f"[UNet] Model ağırlıkları yüklendi: {pretrained_path}")
    model.to(device)
    model.eval()
    return model


def predict_mask(unet_model, input_tensor):
    """
    Segmentasyon maskesi üretir. Çok sınıflı modelde çekirdek (sınıf 2) maskesi döner.
    Döndürür: [H, W] uint8 (255 = çekirdek / lezyon, 0 = diğer)
    """
    with torch.no_grad():
        logits = unet_model(input_tensor)
        if logits.shape[1] == 1:
            preds = (torch.sigmoid(logits) > 0.5).float()[:, 0]
        else:
            preds = (logits.argmax(dim=1) == logits.shape[1] - 1).float()
    return (preds[0].cpu().numpy() * 255).astype('uint8')
