# Mock data (fictional)

All files are linked by license number. Expected outcomes live here, not in applications.json.

| ID | Profile | Expected | Tests |
|---|---|---|---|
| APP-001 | Clean, experienced driver (20 yrs), Honda Civic | APPROVE | Happy path |
| APP-002 | Newer driver (2 yrs), 1 minor violation, 28k miles, fair credit | REFER | Borderline judgment |
| APP-003 | DUI, 2 at-fault accidents, 3 claims, poor credit | DENY | Clear high risk |
| APP-004 | Clean profile; credit bureau always times out | REFER (escalated) | Retry → escalate |
| APP-005 | Clean profile; credit bureau times out once | APPROVE | Retry → recover |
| APP-006 | Missing date of birth and vehicle | REFER (later steps skipped) | Missing-data routing |
| APP-007 | Age 20, licensed 1 yr, high-theft Charger, poor credit | DENY | High risk without a DUI |
| APP-008 | Clean profile, very messy formatting | APPROVE | Intake normalization |

APP-004 and APP-005 only time out with `underwriting run ... --simulate-failures`; without the
flag the mock credit bureau always answers.
