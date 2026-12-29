# Call scoring results

300 test calls, same calls for every scorer.

| Scorer | Intent accuracy | Intent macro-F1 | Area accuracy | Steps precision | Steps recall | Steps F1 | All steps right | Scorecard agrees | Unusable answers |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 90.3% | 87.7% | 96.0% | 91.5% | 87.4% | 89.4% | 64.0% | 88.0% | 0 |
| gemini-3.5-flash-lite | 84.7% | 82.4% | 89.3% | 77.1% | 74.8% | 76.0% | 36.7% | 77.3% | 0 |

Baseline on all 1004 test calls: intent accuracy 91.5%, steps F1 90.0%, scorecard agrees 88.4%.

## Scorecard flags

The guide lists the steps each intent needs. By the system log, **152 of 300** calls are missing at least one of them.

| Scorer | Calls flagged | Flag recall (true gaps caught) | Flag precision (flags that are real) |
|---|---|---|---|
| baseline | 142 | 84.9% | 90.8% |
| gemini-3.5-flash-lite | 204 | 94.7% | 70.6% |

## Is the difference real?

Paired bootstrap over calls, 95% interval (second minus first).

| Comparison | Intent accuracy | Steps F1 | Scorecard agreement |
|---|---|---|---|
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
