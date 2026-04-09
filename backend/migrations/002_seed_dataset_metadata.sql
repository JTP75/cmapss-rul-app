-- 002_seed_dataset_metadata.sql
-- Inserts the four CMAPSS dataset descriptors (idempotent via INSERT OR IGNORE).

INSERT OR IGNORE INTO dataset_metadata
    (id, name, operating_conditions, fault_modes, train_engines, test_engines, train_rows, test_rows)
VALUES
    (1, 'FD001', 'ONE (Sea Level)',  'ONE (HPC Degradation)',              100, 100, 20631, 13096),
    (2, 'FD002', 'SIX',             'ONE (HPC Degradation)',              260, 259, 53759, 33991),
    (3, 'FD003', 'ONE (Sea Level)',  'TWO (HPC Degradation, Fan Degradation)', 100, 100, 24720, 16596),
    (4, 'FD004', 'SIX',             'TWO (HPC Degradation, Fan Degradation)', 248, 249, 61249, 41214);
