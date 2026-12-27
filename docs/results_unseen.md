| Run | Held out | Test AUC | Unseen AUC | ADM | BigGAN | GLIDE | Midjourney | SD15 | VQDM | Wukong |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261227-005440-image_resnet50 | none | 0.9887 | - | 0.9778 | 0.9946 | 0.9919 | 0.9801 | 0.9945 | 0.9908 | 0.9911 |
| 20261227-120550-image_resnet50_holdout-latent_diffusion | latent_diffusion | 0.9644 | 0.9143 | 0.9740 | 0.9945 | 0.9938 | 0.9737 | 0.9304* | 0.9861 | 0.8982* |
| 20261227-121353-image_resnet50_holdout-pixel_diffusion | pixel_diffusion | 0.9733 | 0.9234 | 0.8952* | 0.9950 | 0.9517* | 0.9878 | 0.9973 | 0.9919 | 0.9941 |
| 20261227-120227-probe_clip_vitl14 | none | 0.9782 | - | 0.9631 | 0.9889 | 0.9903 | 0.9791 | 0.9822 | 0.9753 | 0.9683 |
| 20261227-120334-probe_clip_vitl14_holdout-latent_diffusion | latent_diffusion | 0.9718 | 0.9410 | 0.9745 | 0.9952 | 0.9933 | 0.9764 | 0.9579* | 0.9814 | 0.9241* |
| 20261227-120407-probe_clip_vitl14_holdout-pixel_diffusion | pixel_diffusion | 0.9739 | 0.9593 | 0.9392* | 0.9879 | 0.9795* | 0.9836 | 0.9847 | 0.9691 | 0.9734 |

\* generator family held out of training: this is an unseen-generator result.
