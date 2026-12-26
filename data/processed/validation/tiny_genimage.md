# Validation: tiny_genimage

Samples: 35000  
Result: passed

## Issues

- **warning** (shortcut): format alone predicts the label for 100.0% of samples
- **warning** (shortcut): color_mode alone predicts the label for 7.9% of samples
- **warning** (shortcut): size alone predicts the label for 74.7% of samples
- **warning** (shortcut): shape alone predicts the label for 48.3% of samples

## Generators

| Generator | Label | Family | Count | Formats | Colour modes | Top sizes | Median KB | Median JPEG quality |
|---|---|---|---|---|---|---|---|---|
| ADM | fake | pixel_diffusion | 2500 | PNG 2500 | RGBA 2500 | 256x256 2500 | 116.6 | - |
| BigGAN | fake | gan | 2500 | PNG 2500 | RGB 2500 | 128x128 2500 | 29.4 | - |
| GLIDE | fake | pixel_diffusion | 2500 | PNG 2500 | RGB 2500 | 256x256 2500 | 74.9 | - |
| Midjourney | fake | proprietary | 2500 | PNG 2500 | RGB 2500 | 1024x1024 2499, 512x512 1 | 1211.2 | - |
| SD15 | fake | latent_diffusion | 2500 | PNG 2500 | RGB 2500 | 512x512 2500 | 448.2 | - |
| VQDM | fake | vq_diffusion | 2500 | PNG 2500 | RGB 2500 | 256x256 2500 | 109.4 | - |
| Wukong | fake | latent_diffusion | 2500 | PNG 2500 | RGB 2500 | 512x512 2500 | 454.3 | - |
| none | real | none | 17500 | JPEG 17500 | RGB 17220, L 280 | 500x375 4360, 500x333 1502, 375x500 1347 | 109.3 | 96.0 |
