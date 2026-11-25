# Commercial Legal Review Playbook

Internal compliance standards for reviewing vendor Master Services Agreements (MSAs) and Mutual Non-Disclosure Agreements (NDAs).

## Policy Threshold Summary

| Policy ID | Domain | Standard Position | Acceptable Fallback | Escalation Trigger |
| :--- | :--- | :--- | :--- | :--- |
| POL-CONF-01 | Confidentiality | 3-year survival post-termination; no residual memory carveout | 4-year survival; strict exclusion of technical benchmarks from residuals | Survival >= 5 years or broad residual knowledge license |
| POL-LIAB-02 | Liability Cap | Mutual cap >= 12 months fees; mutual consequential damages waiver | Mutual cap >= 6 months fees; reciprocal super-cap <= 2x fees for IP/privacy | One-way uncapped consequential damages or vendor cap < 6 months |
| POL-DATA-03 | Data Privacy | In-region residency or DPA with 30-day advance subprocessor objection | SCCs + 15-day advance email notice of new subprocessors | Unilateral subprocessor changes <= 10 days or missing residency guarantees |
| POL-IP-04 | IP Ownership | Customer owns deliverables and raw data; no license back beyond service delivery | Anonymized aggregate telemetry strictly for uptime/security monitoring | Vendor claims ownership over workflow logic derived from Customer input |
| POL-TERM-05 | Term & Renewal | 30-day non-renewal notice; explicit renewal fee cap <= 5% | 45-day notice; fee increase <= 7% | Auto-renewal notice >= 60 days or annual uplift > 8% |

## POL-CONF-01: Confidentiality & Survival
General commercial confidential information should expire after three (3) years. Survival windows of five (5) years or longer create indefinite tracking overhead for engineering teams. Broad "residual knowledge" clauses must be rejected when proprietary architecture diagrams or model weights may be shared.

## POL-LIAB-02: Liability Caps & Carveouts
Any carveout removing the liability cap must be strictly mutual (IP infringement, confidentiality breach, or gross negligence) and never impose asymmetric uncapped consequential damages on Customer alone.

## POL-DATA-03: Data Residency & Subprocessors
Cross-border transfers require explicit contractual safeguards (India DPDP Act / EU SCCs) and at least fifteen (15) to thirty (30) days advance written notice allowing Customer to object before new subprocessors handle customer identifiers.

## POL-TERM-05: Auto-Renewal & Governing Law
Non-renewal notice periods longer than forty-five (45) days require Legal & Finance sign-off. Default governing law is India (Mumbai) or US (Delaware/New York); foreign seats such as Singapore require General Counsel approval.
