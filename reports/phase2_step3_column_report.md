
## A. Column profile - TRAIN
max_values_per_card = 1 means the column never changes for the same card (it describes the customer).
```
                         dtype   unique  unique_%  max_values_per_card
column                                                                
Unnamed: 0               int64  1296675  100.0000                 3123
trans_date_trans_time      str  1274791   98.3123                 3123
cc_num                   int64      983    0.0758                    1
merchant                   str      693    0.0534                  678
category                   str       14    0.0011                   14
amt                    float64    52928    4.0818                 2796
first                      str      352    0.0271                    1
last                       str      481    0.0371                    1
gender                     str        2    0.0002                    1
street                     str      983    0.0758                    1
city                       str      894    0.0689                    1
state                      str       51    0.0039                    1
zip                      int64      970    0.0748                    1
lat                    float64      968    0.0747                    1
long                   float64      969    0.0747                    1
city_pop                 int64      879    0.0678                    1
job                        str      494    0.0381                    1
dob                        str      968    0.0747                    1
trans_num                  str  1296675  100.0000                 3123
unix_time                int64  1274823   98.3148                 3123
merch_lat              float64  1247805   96.2311                 3120
merch_long             float64  1275745   98.3859                 3122
is_fraud                 int64        2    0.0002                    2
```

## A. Column profile - TEST
max_values_per_card = 1 means the column never changes for the same card (it describes the customer).
```
                         dtype  unique  unique_%  max_values_per_card
column                                                               
Unnamed: 0               int64  555719  100.0000                 1474
trans_date_trans_time      str  544760   98.0280                 1474
cc_num                   int64     924    0.1663                    1
merchant                   str     693    0.1247                  589
category                   str      14    0.0025                   14
amt                    float64   37256    6.7041                 1389
first                      str     341    0.0614                    1
last                       str     471    0.0848                    1
gender                     str       2    0.0004                    1
street                     str     924    0.1663                    1
city                       str     849    0.1528                    1
state                      str      50    0.0090                    1
zip                      int64     912    0.1641                    1
lat                    float64     910    0.1638                    1
long                   float64     910    0.1638                    1
city_pop                 int64     835    0.1503                    1
job                        str     478    0.0860                    1
dob                        str     910    0.1638                    1
trans_num                  str  555719  100.0000                 1474
unix_time                int64  544760   98.0280                 1474
merch_lat              float64  546490   98.3393                 1474
merch_long             float64  551770   99.2894                 1473
is_fraud                 int64       2    0.0004                    2
```

## B. Test rows whose value also exists in Train
```
Unnamed: 0  : 100.000%
cc_num      :  99.971%
merchant    : 100.000%
category    : 100.000%
first       :  99.994%
last        :  99.991%
gender      : 100.000%
street      :  99.971%
city        :  99.978%
state       : 100.000%
zip         :  99.972%
job         :  99.995%
dob         :  99.971%
trans_num   :   0.000%
```

## C. Unnamed: 0
```
TRAIN: equals 0..n-1 = True | min = 0 | max = 1296674 | corr with is_fraud = -0.0048
TEST: equals 0..n-1 = True | min = 0 | max = 555718 | corr with is_fraud = -0.0139
```

## D. trans_num format
```
TRAIN: unique = 1,296,675 of 1,296,675 | rows that are 32 hex characters = 100.00%
TEST: unique = 555,719 of 555,719 | rows that are 32 hex characters = 100.00%
```

## E. Customer identity columns
```
TRAIN: cards = 983 | distinct (cc_num, first, last, dob, street) = 983 | distinct (cc_num, zip) = 983
TEST: cards = 924 | distinct (cc_num, first, last, dob, street) = 924 | distinct (cc_num, zip) = 924
```

## F. merchant
```
TRAIN: merchants = 693 | max categories for one merchant = 2 | merchants with more than 1 category = 7
TEST: merchants = 693 | max categories for one merchant = 2 | merchants with more than 1 category = 7
```

## G. Card-level fraud rate: Train vs Test (descriptive)
```
Shared cards: 908
Correlation between a card's fraud rate in Train and in Test: -0.4345
```