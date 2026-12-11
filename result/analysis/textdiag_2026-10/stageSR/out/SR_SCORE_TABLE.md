# SR first scoring (validation query x opt_train gallery; BIOG final DNA, plain view)

Not a significance test. Intervals = paired query bootstrap (1,000, seed 0). SR AP@R is not comparable with legacy mAP@R; COCO action-word sharing is not relation retrieval; Flickr axes are provisional (no contribution gate); the CPD s42 bootstrap is over queries (not seed reproducibility); text-OFF runs are a different recipe (not a single-flag contrast).

## COCO
query 1000 / gallery 9000

coverage (annotation-only, identical for every model): axis | coverage | judged-pair exclusion | queries without a judged gallery
|axis|coverage|judged excl.|queries w/o judged|
|---|---|---|---|
|O|1.000|0.000|0|
|O-p|0.999|0.004|1|
|A|0.513|0.732|487|
|L|0.458|0.795|542|
|A1|0.851|0.269|149|
|L1|0.681|0.530|319|

### A layer (full 15-nt DNA Hamming): binary AP@R per axis, graded nDCG

|model|O AP (N)|O-p AP (N)|A AP (N)|L AP (N)|nDCG@10|nDCG@100|nDCG@1000|
|---|---|---|---|---|---|---|---|
|CPD_s42|0.462 (1000)|0.380 (999)|0.212 (513)|0.439 (458)|0.467|0.511|0.524|
|CURRENT_s42|0.469 (1000)|0.377 (999)|0.214 (513)|0.410 (458)|0.470|0.509|0.523|
|CURRENT_s43|0.451 (1000)|0.374 (999)|0.212 (513)|0.414 (458)|0.460|0.500|0.518|
|CURRENT_s44|0.453 (1000)|0.373 (999)|0.218 (513)|0.420 (458)|0.455|0.496|0.519|
|OFF_s42|0.352 (1000)|0.257 (999)|0.164 (513)|0.283 (458)|0.425|0.433|0.399|
|OFF_s43|0.359 (1000)|0.257 (999)|0.171 (513)|0.295 (458)|0.417|0.432|0.401|
|OFF_s44|0.355 (1000)|0.242 (999)|0.158 (513)|0.296 (458)|0.385|0.409|0.387|
|chance|0.198|0.048|0.110|0.069|0.082|0.101|0.182|
|CURRENT mean (SD, 3 seeds)|0.458 (0.010)|0.375 (0.002)|0.215 (0.003)|0.415 (0.005)|0.461 (0.008)|0.502 (0.007)|0.520 (0.002)|
|OFF mean (SD, 3 seeds)|0.355 (0.004)|0.252 (0.009)|0.164 (0.006)|0.291 (0.007)|0.409 (0.021)|0.425 (0.013)|0.396 (0.007)|

Paired differences (query bootstrap 95% interval):

|contrast|O/ap|O-p/ap|A/ap|L/ap|graded/ndcg10|graded/ndcg100|graded/ndcg1000|
|---|---|---|---|---|---|---|---|
|CPD_s42 - CURRENT_s42|-0.007 [-0.015, -0.000]|0.003 [-0.004, 0.010]|-0.001 [-0.007, 0.004]|0.030 [0.019, 0.040]|-0.002 [-0.010, 0.006]|0.001 [-0.006, 0.009]|0.001 [-0.004, 0.006]|
|CURRENT_s42 - OFF_s42|0.117 [0.109, 0.126]|0.120 [0.110, 0.130]|0.050 [0.043, 0.056]|0.127 [0.111, 0.142]|0.045 [0.034, 0.054]|0.077 [0.067, 0.087]|0.124 [0.117, 0.132]|
|CURRENT_s43 - OFF_s43|0.092 [0.084, 0.101]|0.117 [0.107, 0.128]|0.042 [0.036, 0.048]|0.120 [0.102, 0.137]|0.043 [0.033, 0.052]|0.068 [0.058, 0.078]|0.118 [0.110, 0.126]|
|CURRENT_s44 - OFF_s44|0.098 [0.089, 0.106]|0.131 [0.120, 0.141]|0.060 [0.053, 0.067]|0.125 [0.108, 0.140]|0.069 [0.059, 0.080]|0.086 [0.076, 0.098]|0.132 [0.123, 0.140]|
|CURRENT - OFF: seeds with interval > 0 / < 0|3 / 0|3 / 0|3 / 0|3 / 0|3 / 0|3 / 0|3 / 0|

### B layer (one slot's codon only, no tie-break): AP@R slot x axis. Compare slots WITHIN a column; compare with OFF in the same cell.

CPD_s42:

|slot|O|O-p|A|L|
|---|---|---|---|---|
|0|0.344|0.246|0.155|0.214|
|1|0.423|0.226|0.147|0.231|
|2|0.350|0.267|0.165|0.330|
|3|0.271|0.182|0.203|0.228|
|4|0.319|0.236|0.155|0.412|
|chance|0.198|0.048|0.110|0.069|

CURRENT (mean of 3 seeds):

|slot|O|O-p|A|L|
|---|---|---|---|---|
|0|0.315|0.200|0.150|0.227|
|1|0.434|0.254|0.155|0.233|
|2|0.347|0.242|0.158|0.279|
|3|0.274|0.181|0.217|0.195|
|4|0.296|0.220|0.150|0.385|
|chance|0.198|0.048|0.110|0.069|

OFF (mean of 3 seeds):

|slot|O|O-p|A|L|
|---|---|---|---|---|
|0|0.344|0.220|0.151|0.224|
|1|0.286|0.172|0.144|0.214|
|2|0.279|0.165|0.140|0.211|
|3|0.281|0.158|0.141|0.208|
|4|0.284|0.161|0.145|0.213|
|chance|0.198|0.048|0.110|0.069|

CURRENT_s - OFF_s per cell: mean difference over 3 seeds; seeds whose interval is > 0 / < 0:

|slot|O|O-p|A|L|
|---|---|---|---|---|
|0|-0.029 (0/3)|-0.021 (1/2)|-0.001 (1/2)|0.003 (1/0)|
|1|0.149 (3/0)|0.082 (3/0)|0.010 (2/0)|0.019 (2/0)|
|2|0.067 (3/0)|0.078 (3/0)|0.018 (3/0)|0.068 (3/0)|
|3|-0.008 (1/2)|0.023 (2/0)|0.076 (3/0)|-0.013 (0/2)|
|4|0.013 (1/0)|0.059 (3/0)|0.005 (2/0)|0.172 (3/0)|

### Pair sharing (slot codon equal vs axis element shared), judged validation x opt_train pairs

|slot / axis|CURRENT precision|OFF precision|base rate|CURRENT lift|OFF lift|CURRENT recall|OFF recall|precision support (CURRENT s42)|
|---|---|---|---|---|---|---|---|---|
|slot0/O|0.637|0.657|0.341|1.87|1.93|0.041|0.052|196863|
|slot0/O-p|0.409|0.400|0.084|4.87|4.76|0.107|0.122|196090|
|slot0/A|0.228|0.213|0.109|2.09|1.96|0.053|0.059|62595|
|slot0/L|0.385|0.373|0.067|5.75|5.57|0.166|0.167|50518|
|slot1/O|0.813|0.436|0.341|2.39|1.28|0.079|0.166|278988|
|slot1/O-p|0.370|0.140|0.084|4.41|1.67|0.145|0.216|277551|
|slot1/A|0.188|0.141|0.109|1.73|1.30|0.082|0.186|109158|
|slot1/L|0.324|0.138|0.067|4.84|2.06|0.175|0.250|58048|
|slot2/O|0.673|0.429|0.341|1.97|1.26|0.074|0.138|352764|
|slot2/O-p|0.347|0.151|0.084|4.13|1.80|0.155|0.196|350273|
|slot2/A|0.189|0.147|0.109|1.74|1.35|0.079|0.158|119335|
|slot2/L|0.374|0.151|0.067|5.59|2.26|0.245|0.216|81264|
|slot3/O|0.411|0.444|0.341|1.21|1.30|0.083|0.154|626310|
|slot3/O-p|0.220|0.148|0.084|2.62|1.76|0.180|0.208|623073|
|slot3/A|0.274|0.146|0.109|2.52|1.34|0.177|0.173|169252|
|slot3/L|0.194|0.149|0.067|2.89|2.22|0.250|0.232|166465|
|slot4/O|0.588|0.415|0.341|1.73|1.22|0.057|0.155|289655|
|slot4/O-p|0.362|0.136|0.084|4.32|1.62|0.141|0.207|288619|
|slot4/A|0.198|0.139|0.109|1.82|1.28|0.064|0.176|92952|
|slot4/L|0.541|0.135|0.067|8.07|2.02|0.348|0.246|83906|

## NUS
query 1050 / gallery 9450

coverage (annotation-only, identical for every model): axis | coverage | judged-pair exclusion | queries without a judged gallery
|axis|coverage|judged excl.|queries w/o judged|
|---|---|---|---|
|object|0.607|0.627|413|
|scene|0.804|0.359|206|
|ambiguous|0.201|0.960|839|

### A layer (full 15-nt DNA Hamming): binary AP@R per axis, graded nDCG

|model|object AP (N)|scene AP (N)|nDCG@10|nDCG@100|nDCG@1000|
|---|---|---|---|---|---|
|CPD_s42|0.442 (637)|0.624 (844)|0.558|0.544|0.554|
|CURRENT_s42|0.436 (637)|0.611 (844)|0.547|0.532|0.535|
|CURRENT_s43|0.428 (637)|0.618 (844)|0.549|0.532|0.532|
|CURRENT_s44|0.446 (637)|0.619 (844)|0.566|0.546|0.547|
|OFF_s42|0.371 (637)|0.589 (844)|0.518|0.506|0.493|
|OFF_s43|0.388 (637)|0.584 (844)|0.520|0.505|0.492|
|OFF_s44|0.376 (637)|0.592 (844)|0.530|0.513|0.492|
|chance|0.184|0.508|0.217|0.226|0.299|
|CURRENT mean (SD, 3 seeds)|0.437 (0.009)|0.616 (0.004)|0.554 (0.010)|0.537 (0.008)|0.538 (0.008)|
|OFF mean (SD, 3 seeds)|0.378 (0.009)|0.588 (0.004)|0.523 (0.006)|0.508 (0.005)|0.492 (0.000)|

Paired differences (query bootstrap 95% interval):

|contrast|object/ap|scene/ap|graded/ndcg10|graded/ndcg100|graded/ndcg1000|
|---|---|---|---|---|---|
|CPD_s42 - CURRENT_s42|0.006 [-0.004, 0.014]|0.013 [0.008, 0.018]|0.011 [0.003, 0.020]|0.011 [0.006, 0.017]|0.019 [0.014, 0.024]|
|CURRENT_s42 - OFF_s42|0.066 [0.056, 0.075]|0.022 [0.017, 0.027]|0.029 [0.019, 0.038]|0.027 [0.019, 0.034]|0.042 [0.036, 0.048]|
|CURRENT_s43 - OFF_s43|0.039 [0.031, 0.048]|0.034 [0.028, 0.039]|0.029 [0.021, 0.039]|0.027 [0.019, 0.034]|0.041 [0.034, 0.047]|
|CURRENT_s44 - OFF_s44|0.070 [0.061, 0.079]|0.027 [0.022, 0.032]|0.036 [0.028, 0.045]|0.033 [0.026, 0.040]|0.055 [0.049, 0.061]|
|CURRENT - OFF: seeds with interval > 0 / < 0|3 / 0|3 / 0|3 / 0|3 / 0|3 / 0|

### B layer (one slot's codon only, no tie-break): AP@R slot x axis. Compare slots WITHIN a column; compare with OFF in the same cell.

CPD_s42:

|slot|object|scene|
|---|---|---|
|0|0.304|0.535|
|1|0.405|0.562|
|2|0.245|0.571|
|3|0.364|0.568|
|4|0.301|0.600|
|chance|0.184|0.508|

CURRENT (mean of 3 seeds):

|slot|object|scene|
|---|---|---|
|0|0.352|0.546|
|1|0.396|0.567|
|2|0.251|0.565|
|3|0.333|0.557|
|4|0.281|0.584|
|chance|0.184|0.508|

OFF (mean of 3 seeds):

|slot|object|scene|
|---|---|---|
|0|0.345|0.548|
|1|0.295|0.554|
|2|0.282|0.556|
|3|0.287|0.557|
|4|0.275|0.552|
|chance|0.184|0.508|

CURRENT_s - OFF_s per cell: mean difference over 3 seeds; seeds whose interval is > 0 / < 0:

|slot|object|scene|
|---|---|---|
|0|0.007 (1/1)|-0.003 (1/2)|
|1|0.101 (3/0)|0.013 (2/0)|
|2|-0.032 (0/2)|0.009 (2/0)|
|3|0.046 (3/0)|0.000 (1/1)|
|4|0.006 (1/1)|0.032 (3/0)|

### Pair sharing (slot codon equal vs axis element shared), judged validation x opt_train pairs

|slot / axis|CURRENT precision|OFF precision|base rate|CURRENT lift|OFF lift|CURRENT recall|OFF recall|precision support (CURRENT s42)|
|---|---|---|---|---|---|---|---|---|
|slot0/object|0.658|0.668|0.212|3.11|3.15|0.085|0.086|102796|
|slot0/scene|0.777|0.783|0.652|1.19|1.20|0.027|0.027|142763|
|slot1/object|0.675|0.395|0.212|3.19|1.86|0.110|0.089|129368|
|slot1/scene|0.790|0.734|0.652|1.21|1.13|0.041|0.059|213036|
|slot2/object|0.358|0.406|0.212|1.69|1.92|0.105|0.086|193859|
|slot2/scene|0.814|0.759|0.652|1.25|1.16|0.077|0.054|358965|
|slot3/object|0.548|0.411|0.212|2.59|1.94|0.114|0.080|183515|
|slot3/scene|0.806|0.753|0.652|1.24|1.15|0.058|0.051|389790|
|slot4/object|0.460|0.420|0.212|2.17|1.98|0.093|0.082|179680|
|slot4/scene|0.811|0.756|0.652|1.24|1.16|0.045|0.050|260731|

Conditioned selectivity S_m(a|b) = P(codon equal | a shared, b disjoint) - P(codon equal | a disjoint, b shared)

|slot|S(object|scene) CURRENT|OFF|S(scene|object) CURRENT|OFF|
|---|---|---|---|---|
|0|0.048|0.052|-0.048|-0.052|
|1|0.062|0.009|-0.062|-0.009|
|2|-0.004|0.011|0.004|-0.011|
|3|0.031|0.011|-0.031|-0.011|
|4|0.010|0.014|-0.010|-0.014|

## FLICKR (PROVISIONAL axes: report only, no contribution gate)
query 500 / gallery 4500

coverage (annotation-only, identical for every model): axis | coverage | judged-pair exclusion | queries without a judged gallery
|axis|coverage|judged excl.|queries w/o judged|
|---|---|---|---|
|object|0.864|0.249|68|
|scene|0.718|0.494|141|
|ambiguous|0.478|0.772|261|

### A layer (full 15-nt DNA Hamming): binary AP@R per axis, graded nDCG

|model|object AP (N)|scene AP (N)|nDCG@10|nDCG@100|nDCG@1000|
|---|---|---|---|---|---|
|CPD_s42|0.678 (432)|0.719 (359)|0.625|0.603|0.624|
|CURRENT_s42|0.672 (432)|0.713 (359)|0.611|0.593|0.613|
|CURRENT_s43|0.676 (432)|0.733 (359)|0.623|0.606|0.630|
|CURRENT_s44|0.664 (432)|0.742 (359)|0.626|0.603|0.625|
|OFF_s42|0.650 (432)|0.638 (359)|0.593|0.578|0.569|
|OFF_s43|0.642 (432)|0.652 (359)|0.594|0.580|0.574|
|OFF_s44|0.642 (432)|0.631 (359)|0.599|0.580|0.566|
|chance|0.485|0.471|0.248|0.262|0.360|
|CURRENT mean (SD, 3 seeds)|0.671 (0.006)|0.729 (0.015)|0.620 (0.008)|0.601 (0.007)|0.623 (0.009)|
|OFF mean (SD, 3 seeds)|0.645 (0.005)|0.640 (0.011)|0.595 (0.003)|0.579 (0.001)|0.570 (0.004)|

Paired differences (query bootstrap 95% interval):

|contrast|object/ap|scene/ap|graded/ndcg10|graded/ndcg100|graded/ndcg1000|
|---|---|---|---|---|---|
|CPD_s42 - CURRENT_s42|0.005 [-0.001, 0.012]|0.006 [-0.004, 0.017]|0.014 [0.001, 0.025]|0.011 [0.002, 0.018]|0.011 [0.004, 0.018]|
|CURRENT_s42 - OFF_s42|0.022 [0.015, 0.029]|0.075 [0.066, 0.085]|0.018 [0.007, 0.029]|0.015 [0.005, 0.024]|0.045 [0.036, 0.053]|
|CURRENT_s43 - OFF_s43|0.034 [0.026, 0.043]|0.081 [0.069, 0.093]|0.029 [0.017, 0.042]|0.025 [0.015, 0.035]|0.056 [0.047, 0.065]|
|CURRENT_s44 - OFF_s44|0.022 [0.014, 0.030]|0.111 [0.098, 0.123]|0.027 [0.015, 0.040]|0.024 [0.015, 0.032]|0.059 [0.049, 0.068]|
|CURRENT - OFF: seeds with interval > 0 / < 0|3 / 0|3 / 0|3 / 0|3 / 0|3 / 0|

### B layer (one slot's codon only, no tie-break): AP@R slot x axis. Compare slots WITHIN a column; compare with OFF in the same cell.

CPD_s42:

|slot|object|scene|
|---|---|---|
|0|0.599|0.575|
|1|0.624|0.597|
|2|0.574|0.698|
|3|0.594|0.580|
|4|0.582|0.642|
|chance|0.485|0.471|

CURRENT (mean of 3 seeds):

|slot|object|scene|
|---|---|---|
|0|0.583|0.569|
|1|0.631|0.576|
|2|0.561|0.733|
|3|0.599|0.587|
|4|0.579|0.622|
|chance|0.485|0.471|

OFF (mean of 3 seeds):

|slot|object|scene|
|---|---|---|
|0|0.584|0.558|
|1|0.574|0.571|
|2|0.578|0.580|
|3|0.587|0.574|
|4|0.581|0.570|
|chance|0.485|0.471|

CURRENT_s - OFF_s per cell: mean difference over 3 seeds; seeds whose interval is > 0 / < 0:

|slot|object|scene|
|---|---|---|
|0|-0.001 (0/0)|0.011 (2/0)|
|1|0.057 (3/0)|0.006 (0/0)|
|2|-0.017 (0/3)|0.153 (3/0)|
|3|0.012 (1/0)|0.013 (2/1)|
|4|-0.003 (0/0)|0.052 (3/0)|

### Pair sharing (slot codon equal vs axis element shared), judged validation x opt_train pairs

|slot / axis|CURRENT precision|OFF precision|base rate|CURRENT lift|OFF lift|CURRENT recall|OFF recall|precision support (CURRENT s42)|
|---|---|---|---|---|---|---|---|---|
|slot0/object|0.754|0.772|0.484|1.56|1.60|0.044|0.041|59555|
|slot0/scene|0.736|0.736|0.469|1.57|1.57|0.045|0.042|37769|
|slot1/object|0.868|0.823|0.484|1.80|1.70|0.063|0.044|55854|
|slot1/scene|0.734|0.798|0.469|1.56|1.70|0.052|0.048|34406|
|slot2/object|0.627|0.799|0.484|1.30|1.65|0.096|0.047|109888|
|slot2/scene|0.894|0.787|0.469|1.91|1.68|0.186|0.048|99037|
|slot3/object|0.768|0.811|0.484|1.59|1.68|0.071|0.045|79616|
|slot3/scene|0.748|0.810|0.469|1.59|1.73|0.073|0.051|53547|
|slot4/object|0.760|0.800|0.484|1.57|1.65|0.053|0.043|48710|
|slot4/scene|0.829|0.802|0.469|1.77|1.71|0.063|0.048|37699|

Conditioned selectivity S_m(a|b) = P(codon equal | a shared, b disjoint) - P(codon equal | a disjoint, b shared) (PROVISIONAL)

|slot|S(object|scene) CURRENT|OFF|S(scene|object) CURRENT|OFF|
|---|---|---|---|---|
|0|0.002|0.003|-0.002|-0.003|
|1|0.023|-0.001|-0.023|0.001|
|2|-0.151|0.000|0.151|-0.000|
|3|0.001|-0.005|-0.001|0.005|
|4|-0.019|-0.007|0.019|0.007|

