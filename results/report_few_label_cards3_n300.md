# Call scoring results

300 test calls, same calls for every scorer.

`baseline-3shot` and `+cards3` use the same 165 labeled training calls (3 per intent, seed 0); `baseline` uses all 8,034.

| Scorer | Intent accuracy | Intent macro-F1 | Area accuracy | Steps precision | Steps recall | Steps F1 | All steps right | Scorecard agrees | Unusable answers |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 90.3% | 87.7% | 96.0% | 91.5% | 87.4% | 89.4% | 64.0% | 88.0% | 0 |
| baseline-3shot | 66.3% | 60.2% | 83.0% | 86.7% | 41.0% | 55.6% | 15.3% | 67.7% | 0 |
| gemini-3.5-flash-lite | 84.7% | 82.4% | 89.3% | 77.1% | 74.8% | 76.0% | 36.7% | 77.3% | 0 |
| gemini-3.5-flash-lite+cards3 | 83.0% | 80.7% | 90.7% | 85.4% | 89.2% | 87.2% | 59.3% | 79.7% | 0 |

Baseline on all 1004 test calls: intent accuracy 91.5%, steps F1 90.0%, scorecard agrees 88.4%.

## Scorecard flags

The guide lists the steps each intent needs. By the system log, **152 of 300** calls are missing at least one of them.

| Scorer | Calls flagged | Flag recall (true gaps caught) | Flag precision (flags that are real) |
|---|---|---|---|
| baseline | 142 | 84.9% | 90.8% |
| baseline-3shot | 249 | 100.0% | 61.0% |
| gemini-3.5-flash-lite | 204 | 94.7% | 70.6% |
| gemini-3.5-flash-lite+cards3 | 113 | 67.1% | 90.3% |

## Is the difference real?

Paired bootstrap over calls, 95% interval (second minus first).

| Comparison | Intent accuracy | Steps F1 | Scorecard agreement |
|---|---|---|---|
| gemini-3.5-flash-lite+cards3 vs gemini-3.5-flash-lite | -1.7 pts [-5.0, +1.3] | +11.3 pts [+8.5, +13.9] | +2.3 pts [-3.7, +8.3] |
| gemini-3.5-flash-lite+cards3 vs baseline-3shot | +16.7 pts [+11.3, +22.3] | +31.6 pts [+28.2, +34.7] | +12.0 pts [+4.3, +19.3] |
| gemini-3.5-flash-lite+cards3 vs baseline | -7.3 pts [-11.3, -3.7] | -2.2 pts [-4.0, -0.4] | -8.3 pts [-13.3, -3.7] |
| gemini-3.5-flash-lite vs baseline | -5.7 pts [-9.3, -2.0] | -13.4 pts [-16.0, -10.8] | -10.7 pts [-16.0, -5.7] |

## baseline: step by step

| Step | Happened | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| `pull-up-account` | 210 | 98.1% | 97.1% | 97.6% | 4 | 6 |
| `verify-identity` | 92 | 89.1% | 89.1% | 89.1% | 10 | 10 |
| `validate-purchase` | 60 | 90.5% | 95.0% | 92.7% | 6 | 3 |
| `membership` | 40 | 75.7% | 70.0% | 72.7% | 9 | 12 |
| `record-reason` | 54 | 88.9% | 74.1% | 80.8% | 5 | 14 |
| `enter-details` | 65 | 93.5% | 89.2% | 91.3% | 4 | 7 |
| `offer-refund` | 22 | 94.1% | 72.7% | 82.1% | 1 | 6 |
| `update-order` | 33 | 75.7% | 84.8% | 80.0% | 9 | 5 |
| `update-account` | 23 | 100.0% | 69.6% | 82.1% | 0 | 7 |
| `make-password` | 15 | 93.8% | 100.0% | 96.8% | 1 | 0 |
| `send-link` | 19 | 86.7% | 68.4% | 76.5% | 2 | 6 |
| `promo-code` | 19 | 84.2% | 84.2% | 84.2% | 3 | 3 |
| `make-purchase` | 18 | 100.0% | 66.7% | 80.0% | 0 | 6 |
| `notify-team` | 22 | 100.0% | 81.8% | 90.0% | 0 | 4 |
| `log-out-in` | 33 | 97.1% | 100.0% | 98.5% | 1 | 0 |
| `try-again` | 22 | 73.9% | 77.3% | 75.6% | 6 | 5 |

Most confused intents (true -> predicted):

- `promo_code_out_of_date` -> `promo_code_invalid`: 2
- `promo_code_invalid` -> `promo_code_out_of_date`: 2
- `status_due_amount` -> `status_due_date`: 2
- `status_due_date` -> `status_due_amount`: 2
- `manage_pay_bill` -> `status_payment_method`: 1
- `manage_upgrade` -> `shopping_cart`: 1
- `credit_card` -> `status`: 1
- `cost` -> `bad_price_competitor`: 1

## baseline-3shot: step by step

| Step | Happened | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| `pull-up-account` | 210 | 85.8% | 98.1% | 91.6% | 34 | 4 |
| `verify-identity` | 92 | 85.2% | 81.5% | 83.3% | 13 | 17 |
| `validate-purchase` | 60 | 100.0% | 35.0% | 51.9% | 0 | 39 |
| `membership` | 40 | 100.0% | 2.5% | 4.9% | 0 | 39 |
| `record-reason` | 54 | 100.0% | 1.9% | 3.6% | 0 | 53 |
| `enter-details` | 65 | n/a | 0.0% | 0.0% | 0 | 65 |
| `offer-refund` | 22 | n/a | 0.0% | 0.0% | 0 | 22 |
| `update-order` | 33 | 100.0% | 6.1% | 11.4% | 0 | 31 |
| `update-account` | 23 | n/a | 0.0% | 0.0% | 0 | 23 |
| `make-password` | 15 | n/a | 0.0% | 0.0% | 0 | 15 |
| `send-link` | 19 | n/a | 0.0% | 0.0% | 0 | 19 |
| `promo-code` | 19 | n/a | 0.0% | 0.0% | 0 | 19 |
| `make-purchase` | 18 | n/a | 0.0% | 0.0% | 0 | 18 |
| `notify-team` | 22 | n/a | 0.0% | 0.0% | 0 | 22 |
| `log-out-in` | 33 | n/a | 0.0% | 0.0% | 0 | 33 |
| `try-again` | 22 | n/a | 0.0% | 0.0% | 0 | 22 |

Most confused intents (true -> predicted):

- `return_stain` -> `return_size`: 4
- `bad_price_yesterday` -> `bad_price_competitor`: 3
- `status_due_amount` -> `status_due_date`: 3
- `return_color` -> `return_size`: 3
- `out_of_stock_one_item` -> `out_of_stock_general`: 3
- `shirt` -> `jeans`: 3
- `promo_code_out_of_date` -> `promo_code_invalid`: 2
- `credit_card` -> `cost`: 2

## gemini-3.5-flash-lite: step by step

| Step | Happened | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| `pull-up-account` | 210 | 94.9% | 89.5% | 92.2% | 10 | 22 |
| `verify-identity` | 92 | 63.2% | 78.3% | 69.9% | 42 | 20 |
| `validate-purchase` | 60 | 97.1% | 55.0% | 70.2% | 1 | 27 |
| `membership` | 40 | 62.7% | 92.5% | 74.7% | 22 | 3 |
| `record-reason` | 54 | 35.6% | 38.9% | 37.2% | 38 | 33 |
| `enter-details` | 65 | 74.3% | 40.0% | 52.0% | 9 | 39 |
| `offer-refund` | 22 | 72.0% | 81.8% | 76.6% | 7 | 4 |
| `update-order` | 33 | 58.3% | 63.6% | 60.9% | 15 | 12 |
| `update-account` | 23 | 86.4% | 82.6% | 84.4% | 3 | 4 |
| `make-password` | 15 | 93.8% | 100.0% | 96.8% | 1 | 0 |
| `send-link` | 19 | 94.4% | 89.5% | 91.9% | 1 | 2 |
| `promo-code` | 19 | 95.0% | 100.0% | 97.4% | 1 | 0 |
| `make-purchase` | 18 | 100.0% | 66.7% | 80.0% | 0 | 6 |
| `notify-team` | 22 | 88.9% | 72.7% | 80.0% | 2 | 6 |
| `log-out-in` | 33 | 93.8% | 90.9% | 92.3% | 2 | 3 |
| `try-again` | 22 | 55.6% | 68.2% | 61.2% | 12 | 7 |

Most confused intents (true -> predicted):

- `manage_dispute_bill` -> `mistimed_billing_never_bought`: 3
- `status` -> `status_quantity`: 3
- `status_shipping_question` -> `membership`: 2
- `refund_initiate` -> `manage_cancel`: 2
- `status` -> `status_mystery_fee`: 2
- `shirt` -> `out_of_stock_one_item`: 2
- `status` -> `cost`: 2
- `manage_pay_bill` -> `manage_payment_method`: 1

Tokens: 729,048 in, 21,566 out; 1.4 s per call.

## gemini-3.5-flash-lite+cards3: step by step

| Step | Happened | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| `pull-up-account` | 210 | 96.6% | 95.2% | 95.9% | 7 | 10 |
| `verify-identity` | 92 | 90.1% | 89.1% | 89.6% | 9 | 10 |
| `validate-purchase` | 60 | 85.2% | 86.7% | 86.0% | 9 | 8 |
| `membership` | 40 | 64.3% | 90.0% | 75.0% | 20 | 4 |
| `record-reason` | 54 | 84.9% | 83.3% | 84.1% | 8 | 9 |
| `enter-details` | 65 | 73.9% | 78.5% | 76.1% | 18 | 14 |
| `offer-refund` | 22 | 76.9% | 90.9% | 83.3% | 6 | 2 |
| `update-order` | 33 | 61.2% | 90.9% | 73.2% | 19 | 3 |
| `update-account` | 23 | 100.0% | 78.3% | 87.8% | 0 | 5 |
| `make-password` | 15 | 93.3% | 93.3% | 93.3% | 1 | 1 |
| `send-link` | 19 | 75.0% | 63.2% | 68.6% | 4 | 7 |
| `promo-code` | 19 | 89.5% | 89.5% | 89.5% | 2 | 2 |
| `make-purchase` | 18 | 90.0% | 100.0% | 94.7% | 2 | 0 |
| `notify-team` | 22 | 90.9% | 90.9% | 90.9% | 2 | 2 |
| `log-out-in` | 33 | 97.1% | 100.0% | 98.5% | 1 | 0 |
| `try-again` | 22 | 75.0% | 81.8% | 78.3% | 6 | 4 |

Most confused intents (true -> predicted):

- `promo_code_invalid` -> `promo_code_out_of_date`: 5
- `refund_initiate` -> `manage_cancel`: 3
- `status_shipping_question` -> `membership`: 2
- `return_size` -> `refund_initiate`: 2
- `out_of_stock_one_item` -> `out_of_stock_general`: 2
- `status` -> `status_mystery_fee`: 2
- `shirt` -> `out_of_stock_one_item`: 2
- `status` -> `cost`: 2

Tokens: 1,545,948 in, 23,346 out; 1.2 s per call.
