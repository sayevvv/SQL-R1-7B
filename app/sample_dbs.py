"""Three realistic SQLite analytical databases with rich seed data for the SQL-R1-7B Gradio demo."""

from __future__ import annotations

from dataclasses import dataclass

from sql_r1.verifier import execute_sql_in_memory


@dataclass(frozen=True)
class SampleQuestion:
    """Complex analytical question with reference GRPO-style solution and a realistic base-model baseline."""

    question: str
    complexity: str
    reference_reasoning: str
    reference_sql: str
    mock_base_reasoning: str
    mock_base_sql: str


@dataclass(frozen=True)
class SampleDatabase:
    """Self-contained SQLite schema + rich seed rows + curated complex questions."""

    key: str
    title: str
    description: str
    sql_context: str
    examples: tuple[SampleQuestion, ...]


ECOMMERCE_CONTEXT = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    region TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    list_price REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    discount_pct REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE returns (
    return_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    return_reason TEXT NOT NULL,
    refund_amount REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

INSERT INTO customers VALUES
    (1, 'Nadia Kusuma', 'Enterprise', 'APAC', '2024-01-12'),
    (2, 'Marcus Vance', 'Pro', 'NA', '2024-02-08'),
    (3, 'Elena Rostova', 'Enterprise', 'EU', '2024-03-19'),
    (4, 'Kenji Takahashi', 'Pro', 'APAC', '2024-04-02'),
    (5, 'Priya Nair', 'Standard', 'APAC', '2024-05-15'),
    (6, 'Lucas Meyer', 'Enterprise', 'EU', '2024-06-21');

INSERT INTO products VALUES
    (10, 'GPU-4090', 'Workstation Accelerator', 'Hardware', 950.0, 1450.0),
    (11, 'NVME-4T', 'Enterprise NVMe 4TB', 'Storage', 180.0, 320.0),
    (12, 'RACK-2U', '2U Edge Server Chassis', 'Hardware', 410.0, 680.0),
    (13, 'SW-OBS', 'Telemetry Suite Annual', 'Software', 40.0, 490.0),
    (14, 'NET-100G', '100GbE Switch Module', 'Networking', 290.0, 540.0);

INSERT INTO orders VALUES
    (1001, 1, '2025-01-05', 'completed', 0.05),
    (1002, 2, '2025-01-14', 'completed', 0.00),
    (1003, 3, '2025-01-22', 'completed', 0.10),
    (1004, 1, '2025-02-03', 'completed', 0.05),
    (1005, 4, '2025-02-11', 'cancelled', 0.00),
    (1006, 6, '2025-02-18', 'completed', 0.08),
    (1007, 5, '2025-03-01', 'completed', 0.00),
    (1008, 3, '2025-03-09', 'completed', 0.05),
    (1009, 2, '2025-03-17', 'completed', 0.00);

INSERT INTO order_items VALUES
    (1, 1001, 10, 2, 1450.0),
    (2, 1001, 11, 4, 320.0),
    (3, 1002, 13, 3, 490.0),
    (4, 1003, 12, 3, 680.0),
    (5, 1003, 14, 2, 540.0),
    (6, 1004, 13, 5, 490.0),
    (7, 1005, 10, 1, 1450.0),
    (8, 1006, 10, 3, 1450.0),
    (9, 1006, 14, 2, 540.0),
    (10, 1007, 11, 2, 320.0),
    (11, 1008, 13, 4, 490.0),
    (12, 1009, 12, 2, 680.0);

INSERT INTO returns VALUES
    (501, 1001, 11, 'DOA unit', 320.0),
    (502, 1006, 14, 'Compatibility mismatch', 540.0);
""".strip()

MANUFACTURING_QA_CONTEXT = """
CREATE TABLE production_lines (
    line_id INTEGER PRIMARY KEY,
    line_code TEXT NOT NULL,
    plant TEXT NOT NULL,
    target_yield_pct REAL NOT NULL
);

CREATE TABLE technicians (
    tech_id INTEGER PRIMARY KEY,
    tech_name TEXT NOT NULL,
    shift TEXT NOT NULL,
    certification_level INTEGER NOT NULL
);

CREATE TABLE batches (
    batch_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL,
    batch_date TEXT NOT NULL,
    units_produced INTEGER NOT NULL,
    units_scrapped INTEGER NOT NULL,
    FOREIGN KEY (line_id) REFERENCES production_lines(line_id)
);

CREATE TABLE inspections (
    inspection_id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL,
    tech_id INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    measured_tolerance_mm REAL NOT NULL,
    FOREIGN KEY (batch_id) REFERENCES batches(batch_id),
    FOREIGN KEY (tech_id) REFERENCES technicians(tech_id)
);

CREATE TABLE defects (
    defect_id INTEGER PRIMARY KEY,
    inspection_id INTEGER NOT NULL,
    defect_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    defect_count INTEGER NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id)
);

INSERT INTO production_lines VALUES
    (1, 'SMT-A1', 'Batam-Plant-1', 98.0),
    (2, 'CNC-B2', 'Batam-Plant-1', 96.5),
    (3, 'ASM-C1', 'Karawang-Plant-2', 97.5),
    (4, 'PKG-D4', 'Karawang-Plant-2', 99.0);

INSERT INTO technicians VALUES
    (10, 'Budi Santoso', 'Day', 3),
    (11, 'Siti Rahmawati', 'Night', 3),
    (12, 'Rizal Hakim', 'Day', 2),
    (13, 'Dewi Lestari', 'Swing', 3);

INSERT INTO batches VALUES
    (201, 1, '2025-02-01', 1000, 12),
    (202, 1, '2025-02-02', 1200, 36),
    (203, 2, '2025-02-01', 800, 40),
    (204, 2, '2025-02-03', 900, 18),
    (205, 3, '2025-02-02', 1500, 45),
    (206, 3, '2025-02-04', 1400, 21),
    (207, 4, '2025-02-03', 2000, 14),
    (208, 4, '2025-02-05', 2200, 28);

INSERT INTO inspections VALUES
    (301, 201, 10, 1, 0.012),
    (302, 202, 11, 0, 0.048),
    (303, 203, 12, 0, 0.061),
    (304, 204, 10, 1, 0.019),
    (305, 205, 13, 0, 0.052),
    (306, 206, 13, 1, 0.015),
    (307, 207, 11, 1, 0.008),
    (308, 208, 12, 0, 0.039);

INSERT INTO defects VALUES
    (401, 302, 'Solder Bridge', 'Critical', 14),
    (402, 302, 'Cold Joint', 'Major', 9),
    (403, 303, 'Dimensional Drift', 'Critical', 22),
    (404, 303, 'Surface Burr', 'Minor', 11),
    (405, 305, 'Torque Under-Spec', 'Critical', 18),
    (406, 305, 'Alignment Offset', 'Major', 12),
    (407, 308, 'Seal Tear', 'Major', 15),
    (408, 301, 'Cosmetic Scratch', 'Minor', 3);
""".strip()

FINANCE_CONTEXT = """
CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    holder_name TEXT NOT NULL,
    account_type TEXT NOT NULL,
    currency TEXT NOT NULL,
    risk_tier TEXT NOT NULL
);

CREATE TABLE merchants (
    merchant_id INTEGER PRIMARY KEY,
    merchant_name TEXT NOT NULL,
    mcc_category TEXT NOT NULL,
    country TEXT NOT NULL
);

CREATE TABLE exchange_rates (
    currency TEXT PRIMARY KEY,
    usd_rate REAL NOT NULL
);

CREATE TABLE transactions (
    tx_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    merchant_id INTEGER NOT NULL,
    tx_date TEXT NOT NULL,
    tx_type TEXT NOT NULL,
    amount_local REAL NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (merchant_id) REFERENCES merchants(merchant_id)
);

CREATE TABLE fraud_alerts (
    alert_id INTEGER PRIMARY KEY,
    tx_id INTEGER NOT NULL,
    rule_triggered TEXT NOT NULL,
    risk_score REAL NOT NULL,
    confirmed_fraud INTEGER NOT NULL,
    FOREIGN KEY (tx_id) REFERENCES transactions(tx_id)
);

INSERT INTO exchange_rates VALUES
    ('USD', 1.00),
    ('EUR', 1.08),
    ('SGD', 0.74),
    ('JPY', 0.0067);

INSERT INTO accounts VALUES
    (1, 'Apex Holdings LLC', 'Corporate', 'USD', 'Low'),
    (2, 'Nordic Freight GmbH', 'Corporate', 'EUR', 'Medium'),
    (3, 'Harbor Retail Pte', 'Merchant', 'SGD', 'High'),
    (4, 'Sakura Tech KK', 'Corporate', 'JPY', 'Low'),
    (5, 'Meridian Labs Inc', 'Corporate', 'USD', 'High');

INSERT INTO merchants VALUES
    (20, 'CloudScale Infra', 'Cloud Services', 'US'),
    (21, 'GlobalAir Cargo', 'Logistics', 'DE'),
    (22, 'FastPay Crypto', 'Digital Assets', 'SG'),
    (23, 'Metro Hardware', 'Electronics', 'JP'),
    (24, 'Offshore Wire Hub', 'Money Transfer', 'CY');

INSERT INTO transactions VALUES
    (9001, 1, 20, '2025-03-01', 'debit', 12500.0, 'settled'),
    (9002, 1, 21, '2025-03-03', 'debit', 8200.0, 'settled'),
    (9003, 2, 21, '2025-03-02', 'debit', 15000.0, 'settled'),
    (9004, 2, 24, '2025-03-05', 'debit', 22000.0, 'flagged'),
    (9005, 3, 22, '2025-03-04', 'debit', 45000.0, 'flagged'),
    (9006, 3, 20, '2025-03-06', 'debit', 11000.0, 'settled'),
    (9007, 4, 23, '2025-03-03', 'debit', 1800000.0, 'settled'),
    (9008, 5, 24, '2025-03-07', 'debit', 31000.0, 'flagged'),
    (9009, 5, 22, '2025-03-08', 'debit', 19500.0, 'declined'),
    (9010, 3, 24, '2025-03-09', 'debit', 28000.0, 'flagged');

INSERT INTO fraud_alerts VALUES
    (701, 9004, 'CROSS_BORDER_VELOCITY', 0.87, 1),
    (702, 9005, 'HIGH_RISK_MCC_SPIKE', 0.94, 1),
    (703, 9008, 'NEW_BENEFICIARY_LIMIT', 0.91, 1),
    (704, 9009, 'HIGH_RISK_MCC_SPIKE', 0.72, 0),
    (705, 9010, 'CROSS_BORDER_VELOCITY', 0.89, 1);
""".strip()


SAMPLE_DATABASES: dict[str, SampleDatabase] = {
    "ecommerce": SampleDatabase(
        key="ecommerce",
        title="E-Commerce Analytics",
        description=(
            "Multi-table SaaS & hardware store schema with customers, products, discounted orders, "
            "line items, and refunds."
        ),
        sql_context=ECOMMERCE_CONTEXT,
        examples=(
            SampleQuestion(
                question=(
                    "For each customer region, compute net revenue after discounts and refunds "
                    "on completed orders only, and rank regions from highest to lowest net revenue."
                ),
                complexity="CTEs + Window Functions",
                reference_reasoning=(
                    "Use two CTEs: first compute discounted completed order line revenue per region "
                    "joining customers, orders, and order_items; second aggregate refunds per region "
                    "by joining returns to completed orders and customers. Combine with LEFT JOIN "
                    "and rank regions using RANK() OVER (ORDER BY net_revenue DESC)."
                ),
                reference_sql=(
                    "WITH gross_rev AS (\n"
                    "    SELECT\n"
                    "        c.region,\n"
                    "        SUM(oi.quantity * oi.unit_price * (1.0 - o.discount_pct)) AS discounted_revenue\n"
                    "    FROM customers c\n"
                    "    JOIN orders o ON c.customer_id = o.customer_id\n"
                    "    JOIN order_items oi ON o.order_id = oi.order_id\n"
                    "    WHERE o.status = 'completed'\n"
                    "    GROUP BY c.region\n"
                    "),\n"
                    "refunds AS (\n"
                    "    SELECT\n"
                    "        c.region,\n"
                    "        SUM(r.refund_amount) AS total_refunds\n"
                    "    FROM returns r\n"
                    "    JOIN orders o ON r.order_id = o.order_id\n"
                    "    JOIN customers c ON o.customer_id = c.customer_id\n"
                    "    WHERE o.status = 'completed'\n"
                    "    GROUP BY c.region\n"
                    ")\n"
                    "SELECT\n"
                    "    g.region,\n"
                    "    ROUND(g.discounted_revenue - COALESCE(r.total_refunds, 0.0), 2) AS net_revenue,\n"
                    "    RANK() OVER (ORDER BY (g.discounted_revenue - COALESCE(r.total_refunds, 0.0)) DESC) AS revenue_rank\n"
                    "FROM gross_rev g\n"
                    "LEFT JOIN refunds r ON g.region = r.region\n"
                    "ORDER BY revenue_rank ASC;"
                ),
                mock_base_reasoning=(
                    "Join customers, orders, order_items, and returns to sum revenue minus refunds by region."
                ),
                mock_base_sql=(
                    "SELECT c.region, SUM(oi.quantity * oi.unit_price - r.refund_amount) AS net_revenue\n"
                    "FROM customers c\n"
                    "JOIN orders o ON c.customer_id = o.customer_id\n"
                    "JOIN order_items oi ON o.order_id = oi.order_id\n"
                    "JOIN returns r ON o.order_id = r.order_id\n"
                    "GROUP BY c.region\n"
                    "ORDER BY net_revenue DESC;"
                ),
            ),
            SampleQuestion(
                question=(
                    "Find the top product by gross profit margin ((unit_price - unit_cost) * quantity) "
                    "within each product category among completed orders."
                ),
                complexity="Window Functions + Multi-Join",
                reference_reasoning=(
                    "Join products, order_items, and completed orders; aggregate total gross profit "
                    "per product and category; apply ROW_NUMBER() partitioned by category ordered by "
                    "gross_profit descending; keep rank = 1."
                ),
                reference_sql=(
                    "WITH product_profit AS (\n"
                    "    SELECT\n"
                    "        p.category,\n"
                    "        p.product_name,\n"
                    "        ROUND(SUM((oi.unit_price - p.unit_cost) * oi.quantity), 2) AS gross_profit\n"
                    "    FROM products p\n"
                    "    JOIN order_items oi ON p.product_id = oi.product_id\n"
                    "    JOIN orders o ON oi.order_id = o.order_id\n"
                    "    WHERE o.status = 'completed'\n"
                    "    GROUP BY p.category, p.product_name\n"
                    "),\n"
                    "ranked AS (\n"
                    "    SELECT\n"
                    "        category,\n"
                    "        product_name,\n"
                    "        gross_profit,\n"
                    "        ROW_NUMBER() OVER (PARTITION BY category ORDER BY gross_profit DESC) AS rn\n"
                    "    FROM product_profit\n"
                    ")\n"
                    "SELECT category, product_name, gross_profit\n"
                    "FROM ranked\n"
                    "WHERE rn = 1\n"
                    "ORDER BY gross_profit DESC;"
                ),
                mock_base_reasoning="Group by category and pick maximum profit.",
                mock_base_sql=(
                    "SELECT category, product_name, MAX((list_price - unit_cost)) AS gross_profit\n"
                    "FROM products\n"
                    "GROUP BY category;"
                ),
            ),
        ),
    ),
    "manufacturing_qa": SampleDatabase(
        key="manufacturing_qa",
        title="Manufacturing Quality Assurance",
        description=(
            "Plant floor production lines, batch scrap metrics, tolerance inspections, technicians, "
            "and severity-graded defect logs."
        ),
        sql_context=MANUFACTURING_QA_CONTEXT,
        examples=(
            SampleQuestion(
                question=(
                    "Identify production lines whose overall yield percentage falls below their "
                    "target_yield_pct, along with total Critical defect counts on those lines."
                ),
                complexity="CTEs + Multi-Join + HAVING",
                reference_reasoning=(
                    "Aggregate produced and scrapped units per production line in one CTE to compute "
                    "actual yield percentage. Aggregate Critical defect counts per line in a second CTE "
                    "joining batches, inspections, and defects. Filter lines where actual_yield_pct < target_yield_pct."
                ),
                reference_sql=(
                    "WITH line_yield AS (\n"
                    "    SELECT\n"
                    "        pl.line_id,\n"
                    "        pl.line_code,\n"
                    "        pl.plant,\n"
                    "        pl.target_yield_pct,\n"
                    "        ROUND(100.0 * (SUM(b.units_produced) - SUM(b.units_scrapped)) / SUM(b.units_produced), 2) AS actual_yield_pct\n"
                    "    FROM production_lines pl\n"
                    "    JOIN batches b ON pl.line_id = b.line_id\n"
                    "    GROUP BY pl.line_id, pl.line_code, pl.plant, pl.target_yield_pct\n"
                    "),\n"
                    "critical_defects AS (\n"
                    "    SELECT\n"
                    "        b.line_id,\n"
                    "        SUM(d.defect_count) AS critical_defect_count\n"
                    "    FROM batches b\n"
                    "    JOIN inspections i ON b.batch_id = i.batch_id\n"
                    "    JOIN defects d ON i.inspection_id = d.inspection_id\n"
                    "    WHERE d.severity = 'Critical'\n"
                    "    GROUP BY b.line_id\n"
                    ")\n"
                    "SELECT\n"
                    "    ly.line_code,\n"
                    "    ly.plant,\n"
                    "    ly.actual_yield_pct,\n"
                    "    ly.target_yield_pct,\n"
                    "    COALESCE(cd.critical_defect_count, 0) AS critical_defect_count\n"
                    "FROM line_yield ly\n"
                    "LEFT JOIN critical_defects cd ON ly.line_id = cd.line_id\n"
                    "WHERE ly.actual_yield_pct < ly.target_yield_pct\n"
                    "ORDER BY (ly.target_yield_pct - ly.actual_yield_pct) DESC;"
                ),
                mock_base_reasoning="Join lines, batches, and defects to check yield below target.",
                mock_base_sql=(
                    "SELECT pl.line_code, AVG(b.units_scrapped) AS avg_scrap, SUM(d.defect_count) AS critical_defect_count\n"
                    "FROM production_lines pl\n"
                    "JOIN batches b ON pl.line_id = b.line_id\n"
                    "JOIN inspections i ON b.batch_id = i.batch_id\n"
                    "JOIN defects d ON i.inspection_id = d.inspection_id\n"
                    "WHERE d.severity = 'Critical'\n"
                    "GROUP BY pl.line_code;"
                ),
            ),
            SampleQuestion(
                question=(
                    "For each shift, calculate the inspection failure rate (%) and average measured "
                    "tolerance in mm across all inspections performed by technicians on that shift."
                ),
                complexity="Multi-Join + Conditional Aggregation",
                reference_reasoning=(
                    "Join technicians and inspections on tech_id, group by shift, compute failure rate "
                    "using SUM(CASE WHEN passed = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), and average "
                    "measured_tolerance_mm."
                ),
                reference_sql=(
                    "SELECT\n"
                    "    t.shift,\n"
                    "    COUNT(i.inspection_id) AS total_inspections,\n"
                    "    ROUND(100.0 * SUM(CASE WHEN i.passed = 0 THEN 1 ELSE 0 END) / COUNT(i.inspection_id), 2) AS failure_rate_pct,\n"
                    "    ROUND(AVG(i.measured_tolerance_mm), 4) AS avg_tolerance_mm\n"
                    "FROM technicians t\n"
                    "JOIN inspections i ON t.tech_id = i.tech_id\n"
                    "GROUP BY t.shift\n"
                    "ORDER BY failure_rate_pct DESC, t.shift ASC;"
                ),
                mock_base_reasoning="Count failed inspections per shift.",
                mock_base_sql=(
                    "SELECT t.shift, COUNT(*) AS failed_inspections\n"
                    "FROM technicians t\n"
                    "JOIN inspections i ON t.tech_id = i.tech_id\n"
                    "WHERE i.passed = 0\n"
                    "GROUP BY t.shift;"
                ),
            ),
        ),
    ),
    "finance": SampleDatabase(
        key="finance",
        title="Financial Transactions & Fraud Ops",
        description=(
            "Multi-currency corporate accounts, merchant categories, FX conversion rates, "
            "transaction ledger, and confirmed fraud alerts."
        ),
        sql_context=FINANCE_CONTEXT,
        examples=(
            SampleQuestion(
                question=(
                    "Compute total USD-equivalent transaction volume and confirmed fraud exposure "
                    "(USD and %) per account, ordered by confirmed fraud USD descending."
                ),
                complexity="Multi-Join + FX Normalization + CTE",
                reference_reasoning=(
                    "Join accounts, exchange_rates, and transactions to normalize every transaction "
                    "amount into USD (`amount_local * usd_rate`). LEFT JOIN fraud_alerts on tx_id "
                    "so non-flagged transactions are preserved, then sum total USD volume and "
                    "confirmed_fraud = 1 USD exposure per account."
                ),
                reference_sql=(
                    "WITH usd_tx AS (\n"
                    "    SELECT\n"
                    "        a.account_id,\n"
                    "        a.holder_name,\n"
                    "        a.risk_tier,\n"
                    "        t.tx_id,\n"
                    "        t.amount_local * er.usd_rate AS amount_usd,\n"
                    "        COALESCE(fa.confirmed_fraud, 0) AS is_fraud\n"
                    "    FROM accounts a\n"
                    "    JOIN exchange_rates er ON a.currency = er.currency\n"
                    "    JOIN transactions t ON a.account_id = t.account_id\n"
                    "    LEFT JOIN fraud_alerts fa ON t.tx_id = fa.tx_id\n"
                    ")\n"
                    "SELECT\n"
                    "    holder_name,\n"
                    "    risk_tier,\n"
                    "    ROUND(SUM(amount_usd), 2) AS total_volume_usd,\n"
                    "    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_usd ELSE 0.0 END), 2) AS confirmed_fraud_usd,\n"
                    "    ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_usd ELSE 0.0 END) / SUM(amount_usd), 2) AS fraud_rate_pct\n"
                    "FROM usd_tx\n"
                    "GROUP BY account_id, holder_name, risk_tier\n"
                    "ORDER BY confirmed_fraud_usd DESC, holder_name ASC;"
                ),
                mock_base_reasoning="Sum transaction amounts where fraud_alerts confirmed_fraud = 1.",
                mock_base_sql=(
                    "SELECT a.holder_name, SUM(t.amount_local) AS fraud_total\n"
                    "FROM accounts a\n"
                    "JOIN transactions t ON a.account_id = t.account_id\n"
                    "JOIN fraud_alerts fa ON t.tx_id = fa.tx_id\n"
                    "WHERE fa.confirmed_fraud = 1\n"
                    "GROUP BY a.holder_name\n"
                    "ORDER BY fraud_total DESC;"
                ),
            ),
            SampleQuestion(
                question=(
                    "List every merchant category with at least one confirmed fraud alert, showing "
                    "its average risk score and total confirmed fraud USD volume."
                ),
                complexity="Multi-Join + HAVING + FX",
                reference_reasoning=(
                    "Join merchants, transactions, accounts, exchange_rates, and fraud_alerts; "
                    "filter confirmed_fraud = 1; group by mcc_category and compute average risk score "
                    "and USD-normalized fraud volume."
                ),
                reference_sql=(
                    "SELECT\n"
                    "    m.mcc_category,\n"
                    "    COUNT(fa.alert_id) AS confirmed_alerts,\n"
                    "    ROUND(AVG(fa.risk_score), 3) AS avg_risk_score,\n"
                    "    ROUND(SUM(t.amount_local * er.usd_rate), 2) AS confirmed_fraud_usd\n"
                    "FROM merchants m\n"
                    "JOIN transactions t ON m.merchant_id = t.merchant_id\n"
                    "JOIN accounts a ON t.account_id = a.account_id\n"
                    "JOIN exchange_rates er ON a.currency = er.currency\n"
                    "JOIN fraud_alerts fa ON t.tx_id = fa.tx_id\n"
                    "WHERE fa.confirmed_fraud = 1\n"
                    "GROUP BY m.mcc_category\n"
                    "HAVING COUNT(fa.alert_id) >= 1\n"
                    "ORDER BY confirmed_fraud_usd DESC;"
                ),
                mock_base_reasoning="Join merchants and fraud_alerts to compute average risk score.",
                mock_base_sql=(
                    "SELECT m.mcc_category, AVG(fa.risk_score) AS avg_risk_score\n"
                    "FROM merchants m\n"
                    "JOIN transactions t ON m.merchant_id = t.merchant_id\n"
                    "JOIN fraud_alerts fa ON t.tx_id = fa.tx_id\n"
                    "GROUP BY m.mcc_category;"
                ),
            ),
        ),
    ),
}


def get_schema_preview_markdown(db: SampleDatabase) -> str:
    """Inspect a sample SQLite DB in memory and render its tables, columns, and row counts."""
    res = execute_sql_in_memory(
        db.sql_context,
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
    )
    if not res.success:
        return f"_Schema inspection failed: {res.error_message}_"

    lines = [f"### {db.title}", db.description, "", "| Table | Columns | Row Count |", "| :--- | :--- | ---: |"]
    for (tbl_name,) in res.rows:
        # Use direct sqlite3 read via verifier-safe schema lookup + row count
        cnt_res = execute_sql_in_memory(db.sql_context, f'SELECT COUNT(*) FROM "{tbl_name}";')
        row_cnt = cnt_res.rows[0][0] if cnt_res.success and cnt_res.rows else 0
        cols_res = execute_sql_in_memory(db.sql_context, f'SELECT * FROM "{tbl_name}" LIMIT 0;')
        col_list = ", ".join(f"`{c}`" for c in cols_res.columns) if cols_res.success else "-"
        lines.append(f"| `{tbl_name}` | {col_list} | {row_cnt} |")
    return "\n".join(lines)
