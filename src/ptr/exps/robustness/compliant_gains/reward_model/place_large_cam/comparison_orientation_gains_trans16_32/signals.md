Raw-signal check, RMS over the clip frames (force / torque: high-passed wrench at the TCP; twist: logged arm_action_without_compliance, rows 0-2 linear and 3-5 angular). If a cell's signals do not differ from the reference, a model change there is not caused by the gains.

| Cell / episode | frames | force RMS | torque RMS | linear twist RMS | angular twist RMS |
|---|---|---|---|---|---|
| demo | 439 | 3.160 | 0.334 | 0.0070 | 0.0154 |
| demo 000 | 271 | 3.539 | 0.354 | 0.0079 | 0.0174 |
| demo 001 | 168 | 2.426 | 0.298 | 0.0054 | 0.0115 |
| wrench2 | 380 | 2.353 | 0.250 | 0.0064 | 0.0161 |
| wrench2 000 | 213 | 2.306 | 0.236 | 0.0061 | 0.0124 |
| wrench2 001 | 167 | 2.410 | 0.267 | 0.0068 | 0.0200 |
| pose16 | 340 | 2.429 | 0.283 | 0.0057 | 0.0146 |
| pose16 000 | 164 | 2.510 | 0.261 | 0.0056 | 0.0141 |
| pose16 001 | 176 | 2.352 | 0.302 | 0.0058 | 0.0149 |
| wrench2pose16 | 442 | 2.473 | 0.286 | 0.0047 | 0.0117 |
| wrench2pose16 000 | 188 | 2.505 | 0.300 | 0.0049 | 0.0110 |
| wrench2pose16 001 | 254 | 2.448 | 0.275 | 0.0046 | 0.0121 |
| trans4_8 | 357 | 1.995 | 0.253 | 0.0055 | 0.0181 |
| trans4_8 002 | 153 | 2.251 | 0.253 | 0.0045 | 0.0141 |
| trans4_8 003 | 204 | 1.779 | 0.252 | 0.0061 | 0.0206 |
| trans4_16 | 294 | 1.852 | 0.286 | 0.0046 | 0.0159 |
| trans4_16 000 | 199 | 1.726 | 0.290 | 0.0044 | 0.0149 |
| trans4_16 001 | 95 | 2.092 | 0.278 | 0.0050 | 0.0177 |
| trans16_32 | 309 | 2.222 | 0.282 | 0.0056 | 0.0152 |
| trans16_32 000 | 172 | 2.121 | 0.283 | 0.0059 | 0.0151 |
| trans16_32 001 | 137 | 2.344 | 0.282 | 0.0052 | 0.0153 |
