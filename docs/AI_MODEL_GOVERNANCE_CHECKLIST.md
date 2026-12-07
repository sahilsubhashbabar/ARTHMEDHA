# ARTHMEDHA – AI Model Governance Checklist

## 1. Data Governance

- [ ] Synthetic dataset source documented.
- [ ] Data dictionary completed.
- [ ] Data types validated.
- [ ] Missing values checked.
- [ ] Duplicate records checked.
- [ ] Data lineage documented.

## 2. Model Development

- [ ] Target variable defined.
- [ ] Feature selection documented.
- [ ] Data leakage reviewed.
- [ ] Training and test data separated.
- [ ] Model performance evaluated.

## 3. Explainability

- [ ] Global SHAP explanation generated.
- [ ] Individual SHAP explanation generated.
- [ ] Feature importance interpreted.
- [ ] Business interpretation documented.

## 4. Fairness

- [ ] Group-based model evaluation completed.
- [ ] False-positive rates compared.
- [ ] False-negative rates compared.
- [ ] Fairness limitations documented.

## 5. Model Monitoring

- [ ] Baseline performance recorded.
- [ ] Data drift monitoring implemented.
- [ ] Performance drift monitoring implemented.
- [ ] Model version history maintained.

## 6. Data Privacy

- [ ] Synthetic data used.
- [ ] Personal information exclusion verified.
- [ ] API credentials protected.
- [ ] Secrets excluded from GitHub.

## 7. GenAI Governance

- [ ] Prompt templates documented.
- [ ] Structured output validation implemented.
- [ ] Hallucination testing completed.
- [ ] Human review workflow implemented.
- [ ] LLM limitations documented.

## 8. Human Oversight

- [ ] Model predictions are advisory.
- [ ] Control findings require human validation.
- [ ] High-risk findings review process tested.
- [ ] Report approval process documented.

## 9. Model Limitations

- Dataset is synthetic.
- Default outcomes are artificially generated.
- Predictions are not calibrated banking PD estimates.
- Performance does not establish real-world credit-risk capability.
- Risk thresholds are illustrative.