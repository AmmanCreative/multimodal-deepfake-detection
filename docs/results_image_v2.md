# Results: 20261228-231103-image_v2

Views: both, alpha 0.1, threshold 0.4705; all chosen on validation.  
Samples: {"train": 14077, "val": 2443, "near_copies_removed": 3, "openfake_test": 4000, "reddit_test": 4000, "tiny_test": 4000}  
'Old' is the v1 centre-crop probe scored on the same test images. 95% bootstrap
intervals in brackets. Every image is scored here, including any that
'mdd predict' would call inconclusive.

| Test | Model | AUC | Accuracy | Recall on fakes | Real called fake |
|---|---|---|---|---|---|
| openfake_test | old | 0.7363 [0.7209, 0.7505] | 0.6865 [0.6720, 0.7003] | 0.7405 [0.7195, 0.7595] | 0.3675 [0.3480, 0.3890] |
| openfake_test | new | 0.9418 [0.9350, 0.9482] | 0.8540 [0.8430, 0.8642] | 0.8560 [0.8415, 0.8705] | 0.1480 [0.1330, 0.1635] |
| reddit_test | old | 0.6283 [0.6081, 0.6490] | 0.7255 [0.7140, 0.7375] | 0.8406 [0.8284, 0.8534] | 0.7299 [0.6989, 0.7608] |
| reddit_test | new | 0.9025 [0.8921, 0.9124] | 0.8325 [0.8215, 0.8438] | 0.8453 [0.8331, 0.8578] | 0.2181 [0.1896, 0.2454] |
| tiny_test | old | 0.9718 [0.9676, 0.9761] | 0.9137 [0.9050, 0.9225] | 0.9079 [0.8954, 0.9198] | 0.0803 [0.0678, 0.0924] |
| tiny_test | new | 0.9786 [0.9748, 0.9820] | 0.9210 [0.9130, 0.9297] | 0.8904 [0.8775, 0.9039] | 0.0482 [0.0392, 0.0572] |

| Test | AUC from size and format only | Too blurry |
|---|---|---|
| openfake_test | 0.9442 | 0.9% |
| reddit_test | 0.7383 | 6.4% |
| tiny_test | 0.9997 | 1.6% |

## Recent generators, on validation images (weaker evidence)

| Generator | Images | Detected |
|---|---|---|
| ChatGPT Images | 53 | 96.2% |
| Google's Nano Banana | 42 | 100.0% |
| Grok Imagine | 24 | 100.0% |
| Seedream | 12 | 91.7% |
| gpt-image-1 | 17 | 88.2% |
| grok-2-image-1212 | 14 | 92.9% |
| nano-banana-2 | 13 | 92.3% |
| seedream-v4.0 | 18 | 88.9% |
| seedream-v4.5 | 20 | 100.0% |

Real called fake: 10.2%

## openfake_test: AUC per generator

| Generator | Fakes | In training | Old | New |
|---|---|---|---|---|
| flux.2-klein-9b | 386 | **no** | 0.6383 | 0.9080 |
| gpt-image-1.5 | 247 | **no** | 0.6566 | 0.9841 |
| illustrious | 254 | **no** | 0.8199 | 0.9995 |
| midjourney-7 | 152 | **no** | 0.7431 | 0.8972 |
| recraft-v3 | 36 | **no** | 0.8066 | 0.7597 |
| veo-3 | 87 | **no** | 0.8217 | 0.9602 |
| wan-video-2.5 | 62 | **no** | 0.7622 | 0.9831 |
| z-image-turbo | 571 | **no** | 0.7833 | 0.9379 |

## reddit_test: AUC per generator

| Generator | Fakes | In training | Old | New |
|---|---|---|---|---|
| reddit | 3193 | **no** | 0.6283 | 0.9025 |

## tiny_test: AUC per generator

| Generator | Fakes | In training | Old | New |
|---|---|---|---|---|
| ADM | 282 | yes | 0.9459 | 0.9803 |
| BigGAN | 288 | yes | 0.9863 | 0.9829 |
| GLIDE | 287 | yes | 0.9801 | 0.9908 |
| Midjourney | 290 | yes | 0.9746 | 0.9619 |
| SD15 | 288 | yes | 0.9793 | 0.9777 |
| VQDM | 283 | yes | 0.9687 | 0.9751 |
| Wukong | 290 | yes | 0.9672 | 0.9815 |
