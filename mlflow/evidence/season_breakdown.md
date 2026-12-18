# Desglose por estación y región — Modelo v1 (`finalista-blend-trial027`)

Definición de estación: `lluviosa si mes ISO in {1,2,3,4,5} (lluviosa==1.0), seca en caso contrario`.

## 1. CV temporal OOF (`train+val`, 4 folds)

### Por estación
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| lluviosa | 5600 | 735 | 0.1312 | 0.4681 | 0.8117 | 0.3093 | 0.8657 | 0.8424 | 0.0265 |
| seca | 6454 | 222 | 0.0344 | 0.2461 | 0.8397 | 0.1214 | 0.7092 | 0.9882 | 0.0153 |


### Por región
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| amazonia | 2156 | 208 | 0.0965 | 0.272 | 0.766 | 0.2763 | 0.9829 | 0.9283 | 0.0137 |
| costa | 4816 | 185 | 0.0384 | 0.3335 | 0.8894 | 0.1177 | 0.7391 | 0.9361 | 0.0156 |
| insular | 112 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0106 |
| sierra | 4970 | 564 | 0.1135 | 0.4942 | 0.8287 | 0.272 | 0.8069 | 0.9068 | 0.031 |


### Por estación × región
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| lluviosa × amazonia | 994 | 116 | 0.1167 | 0.2737 | 0.7215 | 0.3278 | 1.0187 | 0.8243 | 0.0146 |
| lluviosa × costa | 2236 | 178 | 0.0796 | 0.3574 | 0.8322 | 0.22 | 0.862 | 0.8274 | 0.0214 |
| lluviosa × insular | 52 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0139 |
| lluviosa × sierra | 2318 | 441 | 0.1903 | 0.5517 | 0.7954 | 0.3941 | 0.8353 | 0.8696 | 0.0468 |
| seca × amazonia | 1162 | 92 | 0.0792 | 0.2782 | 0.7995 | 0.2323 | 0.9411 | 1.023 | 0.0223 |
| seca × costa | 2580 | 7 | 0.0027 | 0.0076 | 0.7209 | 0.029 | 0.1598 | 0.4103 | 0.0143 |
| seca × insular | 60 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0077 |
| seca × sierra | 2652 | 123 | 0.0464 | 0.2548 | 0.7662 | 0.1654 | 0.7194 | 0.8651 | 0.0223 |


## 2. Test viejo (`2026-05-04`..`2026-08-24`, no ciego)

### Por estación
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| lluviosa | 880 | 32 | 0.0364 | 0.3075 | 0.8814 | 0.1361 | 0.4387 | 1.3323 | 0.0466 |
| seca | 2860 | 69 | 0.0241 | 0.2133 | 0.8765 | 0.0901 | 0.6874 | 1.2647 | 0.0114 |


### Por región
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| amazonia | 697 | 47 | 0.0674 | 0.2739 | 0.7923 | 0.2128 | 0.7226 | 1.1919 | 0.0263 |
| costa | 1462 | 11 | 0.0075 | 0.0416 | 0.8521 | 0.0415 | 0.4504 | 1.0861 | 0.0092 |
| insular | 34 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0037 |
| sierra | 1547 | 43 | 0.0278 | 0.2462 | 0.8379 | 0.1089 | 0.5135 | 1.1509 | 0.027 |


### Por estación × región
| segmento | n | positivos | prevalencia | ap | roc_auc | logloss | oe | slope | ece |
|---|---|---|---|---|---|---|---|---|---|
| lluviosa × amazonia | 164 | 15 | 0.0915 | 0.3995 | 0.8282 | 0.2639 | 0.6101 | 1.5087 | 0.0749 |
| lluviosa × costa | 344 | 3 | 0.0087 | 0.0296 | 0.6804 | 0.0613 | 0.2831 | 0.5474 | 0.0264 |
| lluviosa × insular | 8 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0072 |
| lluviosa × sierra | 364 | 14 | 0.0385 | 0.3193 | 0.9218 | 0.152 | 0.3713 | 1.3999 | 0.0651 |
| seca × amazonia | 533 | 32 | 0.06 | 0.2101 | 0.8021 | 0.1971 | 0.791 | 1.1949 | 0.0231 |
| seca × costa | 1118 | 8 | 0.0072 | 0.0805 | 0.9073 | 0.0353 | 0.5786 | 1.5988 | 0.0075 |
| seca × insular | 26 | 0 | 0.0 | nan | nan | nan | 0.0 | nan | 0.0027 |
| seca × sierra | 1183 | 29 | 0.0245 | 0.2496 | 0.831 | 0.0956 | 0.63 | 1.2573 | 0.0144 |

