-- 1. Total loan applications

SELECT
    COUNT(*) AS total_applications
FROM loan_applications;


-- 2. Approved applications with KYC failure

SELECT *
FROM loan_applications
WHERE kyc_verified = 0
AND approval_status = 'Approved';


-- 3. Maker-checker violations

SELECT *
FROM loan_applications
WHERE maker_id = checker_id
AND approval_status = 'Approved';


-- 4. Document verification failures

SELECT *
FROM loan_applications
WHERE documents_verified = 0
AND approval_status = 'Approved';


-- 5. Approval limit violations

SELECT *
FROM loan_applications
WHERE approval_amount > authorised_limit
AND approval_status = 'Approved';


-- 6. Manual overrides requiring review

SELECT *
FROM loan_applications
WHERE override_flag = 1
AND approval_status = 'Approved';


-- 7. High debt-to-income ratio

SELECT *
FROM loan_applications
WHERE debt_to_income > 0.50;


-- 8. Processing time above illustrative 10-day threshold

SELECT *
FROM loan_applications
WHERE processing_days > 10;


-- 9. Default rate by employment status

SELECT
    employment_status,
    COUNT(*) AS applications,
    AVG(loan_default) AS default_rate
FROM loan_applications
WHERE loan_default IS NOT NULL
GROUP BY employment_status;


-- 10. Applications with previous defaults

SELECT *
FROM loan_applications
WHERE previous_defaults > 0;
