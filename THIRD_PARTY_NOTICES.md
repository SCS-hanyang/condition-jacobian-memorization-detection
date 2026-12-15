# Third-party notices

This repository contains the authors' code only. It does not redistribute any
model weights or training images. Models are downloaded from their official
sources at run time and remain subject to their own terms. The license names
below were read from the linked pages in December 2026. Check the linked page
for the current terms before use.

## Models

| Model | Used for | License as stated by the source | Source |
| --- | --- | --- | --- |
| Stable Diffusion v1.4 | Detection | CreativeML OpenRAIL-M | https://huggingface.co/CompVis/stable-diffusion-v1-4 |
| Stable Diffusion v2.0 | Detection | CreativeML Open RAIL++-M | https://huggingface.co/sd2-community/stable-diffusion-2 |

`sd2-community/stable-diffusion-2` is a community mirror of the deprecated
`stabilityai/stable-diffusion-2` repository.

## Prompt sets

| Prompt set | Origin | License stated by the source |
| --- | --- | --- |
| Memorized prompts for SD v1.4 and SD v2.0 | Webster (2023), *A Reproducible Extraction of Training Images from Diffusion Models* | Not stated |
| MemBench prompts | https://github.com/chunsanHong/MemBench_code | No license file |
| COCO captions | https://huggingface.co/datasets/ChristophSchuhmann/MS_COCO_2017_URL_TEXT | No license tag on the mirror. See https://cocodataset.org/#termsofuse |
| Random token strings | Sampled with the public code of Wen et al. (2024), https://github.com/YuxinWenRick/diffusion_memorization | No license file |
| Lexica prompts | https://huggingface.co/datasets/Gustavosta/Stable-Diffusion-Prompts | Tagged `unknown` |

The memorized prompts are captions of training images. They can make the
listed models reproduce training images. Please use them for auditing and
research only, and take care when sharing reproduced images.
