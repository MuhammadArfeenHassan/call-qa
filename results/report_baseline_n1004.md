# Call scoring results

1004 test calls, same calls for every scorer.

| Scorer | Intent accuracy | Intent macro-F1 | Area accuracy | Steps precision | Steps recall | Steps F1 | All steps right | Scorecard agrees | Unusable answers |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 91.5% | 90.5% | 96.4% | 92.0% | 88.0% | 90.0% | 65.1% | 88.4% | 0 |

Baseline on all 1004 test calls: intent accuracy 91.5%, steps F1 90.0%, scorecard agrees 88.4%.

## Scorecard flags

The guide lists the steps each intent needs. By the system log, **494 of 1004** calls are missing at least one of them.

| Scorer | Calls flagged | Flag recall (true gaps caught) | Flag precision (flags that are real) |
|---|---|---|---|
| baseline | 474 | 86.2% | 89.9% |

## baseline: step by step

| Step | Happened | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| `pull-up-account` | 691 | 96.3% | 98.1% | 97.2% | 26 | 13 |
| `verify-identity` | 345 | 93.5% | 91.9% | 92.7% | 22 | 28 |
| `validate-purchase` | 216 | 95.0% | 95.8% | 95.4% | 11 | 9 |
| `membership` | 133 | 74.5% | 78.9% | 76.6% | 36 | 28 |
| `record-reason` | 163 | 85.3% | 74.8% | 79.7% | 21 | 41 |
| `enter-details` | 200 | 94.0% | 86.0% | 89.8% | 11 | 28 |
| `offer-refund` | 68 | 94.1% | 70.6% | 80.7% | 3 | 20 |
| `update-order` | 134 | 84.6% | 77.6% | 80.9% | 19 | 30 |
| `update-account` | 90 | 94.1% | 71.1% | 81.0% | 4 | 26 |
| `make-password` | 40 | 97.4% | 95.0% | 96.2% | 1 | 2 |
| `send-link` | 56 | 92.0% | 82.1% | 86.8% | 4 | 10 |
| `promo-code` | 52 | 87.5% | 80.8% | 84.0% | 6 | 10 |
| `make-purchase` | 53 | 100.0% | 56.6% | 72.3% | 0 | 23 |
| `notify-team` | 72 | 98.3% | 81.9% | 89.4% | 1 | 13 |
| `log-out-in` | 92 | 92.8% | 97.8% | 95.2% | 7 | 2 |
| `try-again` | 58 | 73.0% | 79.3% | 76.0% | 17 | 12 |

Most confused intents (true -> predicted):

- `promo_code_out_of_date` -> `promo_code_invalid`: 4
- `search_results` -> `slow_speed`: 4
- `promo_code_invalid` -> `promo_code_out_of_date`: 3
- `status_due_date` -> `status_due_amount`: 3
- `return_color` -> `return_size`: 3
- `out_of_stock_one_item` -> `out_of_stock_general`: 3
- `manage_change_address` -> `manage`: 2
- `refund_update` -> `refund_status`: 2
