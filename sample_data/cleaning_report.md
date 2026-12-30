# Data Cleaning Report (students)
Generated: 12 Nov 2026 06:37

## Summary

- Rows in: **1545**  ->  rows out: **1487**  (removed 58, added 0)
- Values repaired (formats, scales, categories, IDs): **7748**
- Impossible values turned into gaps: **67**
- Missing values filled: **830**
- Duplicate rows removed: **45**

## Notes

- Dropout rate in the cleaned data: 21.2% (315 of 1487 students).

## Every fix, in order

| Step | Column | Issue found | Count | Action |
|---|---|---|---|---|
| Columns | (all) | Non-standard column names | 16 | Renamed to the project's standard names |
| Formats | (all) | Placeholders such as 'NA', '?', '-', 'null' | 203 | Converted to real missing values |
| IDs | student_id | Inconsistent ID formats (s12, S-0012, spaces, digits only) | 233 | Standardised to S0012 style |
| Formats | name | Names in UPPER/lower case or with extra spaces | 179 | Trimmed and title-cased |
| Categories | gender | Gender written many ways (M, male, MALE, f ...) | 1010 | Mapped to one standard label |
| Categories | gender | Unrecognised category | 7 | Set to missing (filled later) |
| Categories | department | Department spelt many ways (cse, Computer Science ...) | 1172 | Mapped to one standard label |
| Categories | scholarship | Yes/No written many ways (Y, TRUE, no ...) | 1106 | Mapped to one standard label |
| Categories | residence | Residence written many ways (hostel, HOSTEL, Day-Scholar ...) | 1000 | Mapped to one standard label |
| Categories | year | Year written as '2nd Year', 'Year 2' ... | 1148 | Converted to a number |
| Categories | dropout | Label written as Yes/No/Dropped/Continuing/TRUE ... | 1158 | Converted to 1 (dropped out) / 0 (continuing) |
| Validity | age | Impossible values outside 15-45 | 6 | Set to missing (filled later) |
| Formats | attendance | Numbers stored as text (e.g. '78%', 'Rs. 25,000') | 121 | Extracted the number |
| Scales | attendance | Values on a 0-1 scale (e.g. 0.78) mixed with a 0-100 scale | 58 | Multiplied by 100 |
| Validity | attendance | Slightly above the maximum 100 (rounding/typing) | 1 | Clipped to 100 |
| Validity | attendance | Impossible values outside 0-100 | 4 | Set to missing (filled later) |
| Scales | marks | Values on a 10-point (GPA) scale mixed with a 100-point scale | 51 | Multiplied by 10 |
| Validity | marks | Impossible values outside 0-100 | 4 | Set to missing (filled later) |
| Formats | parent_income | Numbers stored as text (e.g. '78%', 'Rs. 25,000') | 165 | Extracted the number |
| Validity | parent_income | Impossible values outside 1000-500000 | 8 | Set to missing (filled later) |
| Validity | lms_logins_weekly | Impossible values outside 0-60 | 5 | Set to missing (filled later) |
| Formats | assignments_submitted | Numbers stored as text (e.g. '78%', 'Rs. 25,000') | 137 | Extracted the number |
| Validity | assignments_submitted | Impossible values outside 0-100 | 11 | Set to missing (filled later) |
| Validity | days_since_last_login | Placeholder code 999 used instead of a real value | 4 | Set to missing (filled later) |
| Validity | days_since_last_login | Placeholder code 9999 used instead of a real value | 7 | Set to missing (filled later) |
| Validity | days_since_last_login | Placeholder code -1 used instead of a real value | 4 | Set to missing (filled later) |
| Duplicates | (row) | Exact duplicate rows | 36 | Removed |
| Duplicates | student_id | Several different records for the same student | 9 | Merged into one record (most complete values kept) |
| Validity | dropout | Rows with no usable dropout label | 13 | Row removed (cannot train on it) |
| Missing values | age | Missing value | 37 | Filled with the median (20.0) |
| Missing values | year | Missing value | 12 | Filled with the median (2.0) |
| Missing values | attendance | Missing value | 60 | Filled with the median (71.9) |
| Missing values | marks | Missing value | 49 | Filled with the median (61.7) |
| Missing values | parent_income | Missing value | 113 | Filled with the median (26000.0) |
| Missing values | lms_logins_weekly | Missing value | 102 | Filled with the median (8.0) |
| Missing values | assignments_submitted | Missing value | 91 | Filled with the median (78.3) |
| Missing values | days_since_last_login | Missing value | 83 | Filled with the median (2.0) |
| Missing values | peer_interaction_score | Missing value | 157 | Filled with the median (59.8) |
| Missing values | gender | Missing or unrecognised value | 33 | Filled with the most common value ('M') |
| Missing values | department | Missing or unrecognised value | 14 | Filled with the most common value ('CSE') |
| Missing values | scholarship | Missing or unrecognised value | 44 | Filled with the most common value ('No') |
| Missing values | residence | Missing or unrecognised value | 35 | Filled with the most common value ('Day Scholar') |

## Missing values: before and after filling

| Column | Missing before | Missing after |
|---|---|---|
| age | 37 | 0 |
| gender | 33 | 0 |
| department | 14 | 0 |
| year | 12 | 0 |
| attendance | 60 | 0 |
| marks | 49 | 0 |
| parent_income | 113 | 0 |
| lms_logins_weekly | 102 | 0 |
| assignments_submitted | 91 | 0 |
| days_since_last_login | 83 | 0 |
| peer_interaction_score | 157 | 0 |
| scholarship | 44 | 0 |
| residence | 35 | 0 |

## Final dataset profile

| Column | count | mean | std | min | 50% | max |
|---|---|---|---|---|---|---|
| age | 1487.0 | 20.35 | 1.26 | 18.0 | 20.0 | 23.0 |
| year | 1487.0 | 2.37 | 1.08 | 1.0 | 2.0 | 4.0 |
| attendance | 1487.0 | 71.77 | 13.85 | 21.7 | 71.9 | 100.0 |
| marks | 1487.0 | 62.07 | 16.26 | 12.0 | 61.7 | 98.0 |
| parent_income | 1487.0 | 29615.0 | 16867.14 | 6000.0 | 26000.0 | 150000.0 |
| lms_logins_weekly | 1487.0 | 8.03 | 3.68 | 0.0 | 8.0 | 20.0 |
| assignments_submitted | 1487.0 | 77.8 | 13.2 | 31.2 | 78.3 | 100.0 |
| days_since_last_login | 1487.0 | 3.66 | 4.55 | 0.0 | 2.0 | 34.0 |
| peer_interaction_score | 1487.0 | 60.08 | 14.66 | 5.0 | 59.8 | 100.0 |
| dropout | 1487.0 | 0.21 | 0.41 | 0.0 | 0.0 | 1.0 |


# Data Cleaning Report (weekly behaviour)
Generated: 12 Nov 2026 06:37

## Summary

- Rows in: **17139**  ->  rows out: **17512**  (removed 0, added 373)
- Values repaired (formats, scales, categories, IDs): **10294**
- Impossible values turned into gaps: **375**
- Missing values filled: **2452**
- Duplicate rows removed: **246**

## Notes

- 1475 students have usable weekly history (9-12 weeks each).

## Every fix, in order

| Step | Column | Issue found | Count | Action |
|---|---|---|---|---|
| Columns | (all) | Non-standard column names | 5 | Renamed to the project's standard names |
| Formats | (all) | Placeholders such as 'NA', '?', '-' | 432 | Converted to real missing values |
| IDs | student_id | Inconsistent ID formats | 2733 | Standardised to S0012 style |
| Formats | week | Week written as 'Week 3' or 'W3' | 5129 | Converted to the week number |
| Formats | attendance | Numbers stored as text (e.g. '78%', 'Rs. 25,000') | 1029 | Extracted the number |
| Validity | attendance | Slightly above the maximum 100 (rounding/typing) | 15 | Clipped to 100 |
| Validity | attendance | Impossible values outside 0-100 | 28 | Set to missing (filled later) |
| Validity | lms_logins_weekly | Placeholder code -1 used instead of a real value | 20 | Set to missing (filled later) |
| Validity | lms_logins_weekly | Impossible values outside 0-60 | 16 | Set to missing (filled later) |
| Formats | assignments_submitted | Numbers stored as text (e.g. '78%', 'Rs. 25,000') | 971 | Extracted the number |
| Validity | assignments_submitted | Impossible values outside 0-100 | 56 | Set to missing (filled later) |
| Validity | student_id | Weekly rows for students that are not in the student table | 228 | Removed |
| Duplicates | (row) | Exact duplicate rows | 246 | Removed |
| Validity | student_id | Students with fewer than 4 weeks of data | 12 | Their weekly rows removed (too short to show a trend) |
| Missing values | week | Weeks with no record at all inside a student's history | 870 | Rows added and values interpolated |
| Missing values | (values) | Missing weekly values | 1582 | Interpolated between the neighbouring weeks |

## Missing values: before and after filling

| Column | Missing before | Missing after |
|---|---|---|
| attendance | 0 | 0 |
| lms_logins_weekly | 0 | 0 |
| assignments_submitted | 0 | 0 |
