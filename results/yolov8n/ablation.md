# Ablation study - yolov8n

dF1 / dFPPI = change against the full system (negative dF1 or positive dFPPI means the removed input was helping).


## P1, All test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.411 | 0.651 | 0.747 | 0.695 | 3.404 | 0.725 | 0.000 | 0.000 |
| without glare | 0.411 | 0.650 | 0.749 | 0.696 | 3.428 | 0.720 | 0.000 | 0.024 |
| without turbidity | 0.428 | 0.734 | 0.718 | 0.726 | 2.204 | 0.733 | 0.030 | -1.200 |
| without size | 0.399 | 0.592 | 0.750 | 0.662 | 4.393 | 0.699 | -0.034 | 0.989 |
| without contrast | 0.451 | 0.730 | 0.735 | 0.732 | 2.311 | 0.730 | 0.037 | -1.093 |

## P1, Glare test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.411 | 0.394 | 0.882 | 0.545 | 1.773 | 0.762 | 0.000 | 0.000 |
| without glare | 0.411 | 0.389 | 0.882 | 0.540 | 1.814 | 0.809 | -0.005 | 0.041 |
| without turbidity | 0.428 | 0.502 | 0.874 | 0.638 | 1.134 | 0.765 | 0.093 | -0.639 |
| without size | 0.399 | 0.307 | 0.882 | 0.455 | 2.608 | 0.758 | -0.090 | 0.835 |
| without contrast | 0.451 | 0.521 | 0.866 | 0.651 | 1.041 | 0.713 | 0.106 | -0.732 |

## P1, Turbid test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.411 | 0.717 | 0.992 | 0.833 | 1.505 | 0.981 | 0.000 | 0.000 |
| without glare | 0.411 | 0.717 | 0.992 | 0.833 | 1.505 | 0.981 | 0.000 | 0.000 |
| without turbidity | 0.428 | 0.919 | 0.989 | 0.953 | 0.337 | 0.981 | 0.120 | -1.168 |
| without size | 0.399 | 0.697 | 0.992 | 0.818 | 1.663 | 0.982 | -0.014 | 0.158 |
| without contrast | 0.451 | 0.930 | 0.986 | 0.958 | 0.284 | 0.973 | 0.125 | -1.221 |

## P2, All test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.800 | 0.684 | 0.737 | 1.454 | 0.766 | 0.000 | 0.000 |
| without glare | 0.414 | 0.704 | 0.720 | 0.712 | 2.570 | 0.739 | -0.025 | 1.115 |
| without turbidity | 0.500 | 0.800 | 0.684 | 0.737 | 1.454 | 0.766 | 0.000 | 0.000 |
| without size | 0.414 | 0.765 | 0.712 | 0.737 | 1.857 | 0.766 | 0.000 | 0.402 |
| without contrast | 0.587 | 0.800 | 0.668 | 0.728 | 1.417 | 0.762 | -0.009 | -0.037 |

## P2, Glare test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.658 | 0.835 | 0.736 | 0.567 | 0.809 | 0.000 | 0.000 |
| without glare | 0.414 | 0.491 | 0.858 | 0.625 | 1.165 | 0.800 | -0.111 | 0.598 |
| without turbidity | 0.500 | 0.658 | 0.835 | 0.736 | 0.567 | 0.809 | 0.000 | 0.000 |
| without size | 0.414 | 0.586 | 0.858 | 0.696 | 0.794 | 0.816 | -0.040 | 0.227 |
| without contrast | 0.587 | 0.677 | 0.827 | 0.745 | 0.515 | 0.808 | 0.009 | -0.052 |

## P2, Turbid test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.952 | 0.984 | 0.968 | 0.189 | 0.982 | 0.000 | 0.000 |
| without glare | 0.414 | 0.909 | 0.986 | 0.946 | 0.379 | 0.982 | -0.021 | 0.189 |
| without turbidity | 0.500 | 0.952 | 0.984 | 0.968 | 0.189 | 0.982 | 0.000 | 0.000 |
| without size | 0.414 | 0.943 | 0.986 | 0.964 | 0.232 | 0.983 | -0.004 | 0.042 |
| without contrast | 0.587 | 0.957 | 0.984 | 0.970 | 0.168 | 0.982 | 0.003 | -0.021 |
