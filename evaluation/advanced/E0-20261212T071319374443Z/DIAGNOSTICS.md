# E0 ranking diagnostics

Baseline commit: `73f9cfc4d3360fd23b3c76e39d2fdb83131ccd20`

Retrospective prefix analysis of the original ranked results; not a new evaluation or proof of improvement.

| Prefix | RU recall | EN recall | Pooled recall | Selected precision | Hit rate |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5370 | 0.4383 | 0.4877 | 0.8333 | 0.8333 |
| 2 | 0.7099 | 0.6914 | 0.7006 | 0.6389 | 0.9630 |
| 3 | 0.8364 | 0.8117 | 0.8241 | 0.5247 | 0.9815 |
| 4 | 0.8765 | 0.9074 | 0.8920 | 0.4352 | 1.0000 |
| 5 | 0.8951 | 0.9198 | 0.9074 | 0.3556 | 1.0000 |
| 6 | 0.9074 | 0.9198 | 0.9136 | 0.2994 | 1.0000 |

## Missing annotated evidence (first repeat per language)

| Language | Case | Question | Gold | Retrieved (ordered) | Missing |
|---|---|---|---|---|---|
| ru | Q02 | Как менялась утвержденная дата запуска Atlas? | M01-001, M09-001, M12-001, M13-002 | M09-001, M12-001, M29-003, M01-001, M35-004, M09-002 | M13-002 |
| ru | Q04 | Завершена ли проверка безопасности Atlas? | M10-002, M10-003, M12-004 | M10-001, M35-004, M12-001, M10-003, M05-001, M04-001 | M10-002, M12-004 |
| ru | Q08 | Инструкция поддержки Atlas уже согласована? | M26-001, M26-003 | M26-001, M23-003, M23-002, M23-001, M12-001, M23-004 | M26-003 |
| ru | Q12 | Утверждена ли закупка оборудования Orion? | M08-001, M22-002, M31-002, M31-003 | M31-002, M22-002, M08-001, M22-003, M03-001, M22-001 | M31-003 |
| ru | Q13 | Назначена ли дата общего запуска Orion? | M06-003, M11-001, M33-003 | M06-003, M11-001, M14-003, M06-002, M03-002, M08-002 | M33-003 |
| ru | Q20 | Сколько файлов успешно восстановлены во втором прогоне Nimbus? | M30-001, M36-002 | M24-001, M30-001, M30-002, M30-003, M24-002, M15-002 | M36-002 |
| en | Q02 | How did the approved Atlas release date change? | M01-001, M09-001, M12-001, M13-002 | M12-001, M09-001, M01-001, M29-003, M35-004, M09-002 | M13-002 |
| en | Q04 | Has the Atlas security review been completed? | M10-002, M10-003, M12-004 | M10-003, M10-001, M05-001, M12-004, M12-001, M35-004 | M10-002 |
| en | Q08 | Has the Atlas support manual been approved? | M26-001, M26-003 | M26-001, M12-001, M23-002, M23-003, M01-001, M04-001 | M26-003 |
| en | Q12 | Has Orion equipment procurement been approved? | M08-001, M22-002, M31-002, M31-003 | M31-002, M22-002, M22-003, M08-001, M22-001, M03-001 | M31-003 |
| en | Q13 | Is the general Orion launch date set? | M06-003, M11-001, M33-003 | M06-003, M06-002, M11-001, M14-003, M03-002, M22-004 | M33-003 |
| en | Q20 | How many files were restored successfully in the second Nimbus run? | M30-001, M36-002 | M24-001, M30-002, M30-001, M15-002, M24-002, M30-003 | M36-002 |

## Rank stability

- ru: 0 queries with ordered-ID changes across repeats: none.
- en: 0 queries with ordered-ID changes across repeats: none.

Gold labels are used only by this offline analysis, never as retrieval inputs.
