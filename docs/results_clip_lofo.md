| Run | Held out | Test AUC | Unseen AUC | ADM | BigGAN | GLIDE | Midjourney | SD15 | VQDM | Wukong |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261227-120227-probe_clip_vitl14 | none | 0.9782 | - | 0.9631 | 0.9889 | 0.9903 | 0.9791 | 0.9822 | 0.9753 | 0.9683 |
| 20261227-120300-probe_clip_vitl14_holdout-gan | gan | 0.9761 | 0.9747 | 0.9623 | 0.9747* | 0.9885 | 0.9801 | 0.9838 | 0.9738 | 0.9696 |
| 20261227-120334-probe_clip_vitl14_holdout-latent_diffusion | latent_diffusion | 0.9718 | 0.9410 | 0.9745 | 0.9952 | 0.9933 | 0.9764 | 0.9579* | 0.9814 | 0.9241* |
| 20261227-120407-probe_clip_vitl14_holdout-pixel_diffusion | pixel_diffusion | 0.9739 | 0.9593 | 0.9392* | 0.9879 | 0.9795* | 0.9836 | 0.9847 | 0.9691 | 0.9734 |
| 20261227-120440-probe_clip_vitl14_holdout-proprietary | proprietary | 0.9767 | 0.9574 | 0.9696 | 0.9910 | 0.9918 | 0.9574* | 0.9809 | 0.9791 | 0.9671 |
| 20261227-120514-probe_clip_vitl14_holdout-vq_diffusion | vq_diffusion | 0.9769 | 0.9655 | 0.9593 | 0.9875 | 0.9905 | 0.9810 | 0.9837 | 0.9655* | 0.9708 |

\* generator family held out of training: this is an unseen-generator result.
