# Ablation study - yolov8s

dF1 / dFPPI = change against the full system (negative dF1 or positive dFPPI means the removed input was helping).


## P1, All test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.478 | 0.756 | 0.736 | 0.746 | 2.022 | 0.770 | 0.000 | 0.000 |
| without glare | 0.414 | 0.691 | 0.806 | 0.744 | 3.065 | 0.771 | -0.002 | 1.043 |
| without turbidity | 0.478 | 0.770 | 0.733 | 0.751 | 1.861 | 0.772 | 0.005 | -0.161 |
| without size | 0.407 | 0.655 | 0.805 | 0.722 | 3.598 | 0.741 | -0.023 | 1.576 |
| without contrast | 0.479 | 0.739 | 0.769 | 0.754 | 2.302 | 0.754 | 0.008 | 0.280 |

## P1, Glare test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.478 | 0.649 | 0.890 | 0.751 | 0.629 | 0.819 | 0.000 | 0.000 |
| without glare | 0.414 | 0.591 | 0.898 | 0.712 | 0.814 | 0.855 | -0.038 | 0.186 |
| without turbidity | 0.478 | 0.691 | 0.882 | 0.775 | 0.515 | 0.823 | 0.024 | -0.113 |
| without size | 0.407 | 0.514 | 0.898 | 0.653 | 1.113 | 0.812 | -0.098 | 0.485 |
| without contrast | 0.479 | 0.699 | 0.858 | 0.770 | 0.485 | 0.759 | 0.019 | -0.144 |

## P1, Turbid test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.478 | 0.928 | 0.992 | 0.959 | 0.295 | 0.979 | 0.000 | 0.000 |
| without glare | 0.414 | 0.917 | 0.992 | 0.953 | 0.347 | 0.982 | -0.006 | 0.053 |
| without turbidity | 0.478 | 0.950 | 0.981 | 0.965 | 0.200 | 0.979 | 0.006 | -0.095 |
| without size | 0.407 | 0.894 | 0.992 | 0.940 | 0.453 | 0.978 | -0.019 | 0.158 |
| without contrast | 0.479 | 0.950 | 0.981 | 0.965 | 0.200 | 0.965 | 0.006 | -0.095 |

## P2, All test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.806 | 0.740 | 0.772 | 1.509 | 0.775 | 0.000 | 0.000 |
| without glare | 0.500 | 0.808 | 0.739 | 0.772 | 1.491 | 0.776 | 0.000 | -0.017 |
| without turbidity | 0.500 | 0.806 | 0.740 | 0.772 | 1.509 | 0.775 | 0.000 | 0.000 |
| without size | 0.500 | 0.833 | 0.696 | 0.758 | 1.189 | 0.787 | -0.013 | -0.320 |
| without contrast | 0.500 | 0.793 | 0.752 | 0.772 | 1.663 | 0.773 | 0.001 | 0.154 |

## P2, Glare test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.762 | 0.858 | 0.807 | 0.351 | 0.809 | 0.000 | 0.000 |
| without glare | 0.500 | 0.764 | 0.866 | 0.812 | 0.351 | 0.811 | 0.004 | 0.000 |
| without turbidity | 0.500 | 0.762 | 0.858 | 0.807 | 0.351 | 0.810 | 0.000 | 0.000 |
| without size | 0.500 | 0.780 | 0.866 | 0.821 | 0.320 | 0.848 | 0.013 | -0.031 |
| without contrast | 0.500 | 0.748 | 0.866 | 0.803 | 0.381 | 0.802 | -0.004 | 0.031 |

## P2, Turbid test images

| Variant | Threshold | Precision | Recall | F1 | FPPI | AP50 | dF1 | dFPPI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full system | 0.500 | 0.962 | 0.975 | 0.969 | 0.147 | 0.979 | 0.000 | 0.000 |
| without glare | 0.500 | 0.962 | 0.975 | 0.969 | 0.147 | 0.980 | 0.000 | 0.000 |
| without turbidity | 0.500 | 0.962 | 0.975 | 0.969 | 0.147 | 0.980 | 0.000 | 0.000 |
| without size | 0.500 | 0.965 | 0.975 | 0.970 | 0.137 | 0.980 | 0.001 | -0.011 |
| without contrast | 0.500 | 0.962 | 0.978 | 0.970 | 0.147 | 0.979 | 0.001 | 0.000 |
