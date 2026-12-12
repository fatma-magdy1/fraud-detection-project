# Phase 2 - Step 2: Data Quality Report

All numbers below are computed from the original CSV files at run time. No data was modified.

## 1. Train vs Test comparison
```
                                        train                 test
rows                                  1296675               555719
columns                                    23                   23
first_transaction         2019-01-01 00:00:18  2020-06-21 12:14:25
last_transaction          2020-06-21 12:13:37  2020-12-31 23:59:34
missing_values_total                        0                    0
duplicate_rows                              0                    0
duplicate_trans_num                         0                    0
fraud_count                              7506                 2145
fraud_rate_%                           0.5789                0.386
target_values_not_0_1                       0                    0
amt_negative_or_zero                        0                    0
amt_median                              47.52                47.29
amt_max                               28948.9             22768.11
amt_above_train_fence_%                  5.19                 4.98
invalid_coordinates                         0                    0
unparseable_dates                           0                    0
age_under_18_rows                       15568                 6292
timestamp_goes_backwards                    1                    0
unix_time_offset_days            -2557, -2556                -2557
city_pop_skew                            5.59                 5.58
zip_below_10000_rows                    81782                34607
unique_cards                              983                  924
cards_with_fraud                          762                  218
```

amt upper fence (Q3 + 1.5*IQR, computed from TRAIN only): 193.38

## 2. Categories in Test that do not exist in Train
```
category  : 0 unseen values, 0 test rows affected (0.000%)
gender    : 0 unseen values, 0 test rows affected (0.000%)
state     : 0 unseen values, 0 test rows affected (0.000%)
merchant  : 0 unseen values, 0 test rows affected (0.000%)
job       : 3 unseen values, 30 test rows affected (0.005%)
city      : 12 unseen values, 124 test rows affected (0.022%)
```

## 3. Card overlap between Train and Test
```
Cards in both datasets          : 908
Test cards not seen in Train    : 16
Test rows from cards seen in Train: 99.97%
```

## 4. Check of the 'timestamp goes backwards' row (Train)
```
Row index 100532: text timestamp = 2019-02-28 00:02:34 | unix_time converted to a date = 2012-02-29 00:02:34
Train rows whose unix_time date is Feb 29 : 1,859
Train rows whose text date is 2019-02-28  : 3,141
```

## 5. Decisions carried to the next steps
- No rows were deleted in this step.
- amt: keep all values (large amounts are valid).
- unix_time: not used as a feature; sort by unix_time when ordering is needed (decided in Step 4).
- Identifier-like columns (cc_num, street, first, last, zip, ...): decided in Step 3.
- Encoding, scaling and log transforms: postponed to the model training phase (fit on Train only).
- Documented limitations: simulated data (ages under 18, merchant location changes per transaction).