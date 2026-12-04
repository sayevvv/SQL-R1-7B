"""Unit tests for deterministic lexical + FK-graph schema linking."""

from __future__ import annotations

from sql_r1.schema_linker import link_schema, parse_sql_context_tables
from sql_r1.verifier import execute_sql_in_memory


def _build_enterprise_20_table_schema() -> str:
    """Create a realistic 20-table enterprise schema with explicit FKs and a bridge table."""
    core = [
        "CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, full_name TEXT, country TEXT);",
        "CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT, price REAL);",
        "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, FOREIGN KEY (customer_id) REFERENCES customers(customer_id));",
        "CREATE TABLE order_items (item_id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, FOREIGN KEY (order_id) REFERENCES orders(order_id), FOREIGN KEY (product_id) REFERENCES products(product_id));",
        "INSERT INTO customers VALUES (1, 'Ayu Pratama', 'Indonesia'), (2, 'Liam Chen', 'Singapore');",
        "INSERT INTO products VALUES (10, 'GPU Node', 'Hardware', 2500.0);",
        "INSERT INTO orders VALUES (100, 1, '2025-03-01');",
        "INSERT INTO order_items VALUES (1000, 100, 10, 2);",
    ]
    distractors = [
        f"CREATE TABLE legacy_module_{i} (rec_id INTEGER PRIMARY KEY, audit_code_{i} TEXT, status_flag_{i} INTEGER);"
        for i in range(1, 17)
    ]
    return "\n".join(core + distractors)


def test_small_schema_bypasses_pruning_completely() -> None:
    small_ctx = (
        "CREATE TABLE users (id INT, name TEXT);\n"
        "CREATE TABLE logins (id INT, user_id INT, ts TEXT);"
    )
    res = link_schema(small_ctx, "Count logins per user.", threshold_tables=8, max_tables=8)
    assert res.was_pruned is False
    assert res.total_tables == 2
    assert res.pruned_context == small_ctx


def test_large_schema_selects_relevant_tables_and_fk_bridge_and_executes() -> None:
    big_ctx = _build_enterprise_20_table_schema()
    tables, _ = parse_sql_context_tables(big_ctx)
    assert len(tables) == 20

    # Question mentions Indonesia (value in customers) and product price/quantity -> needs orders + order_items bridge!
    question = "What is the total quantity of Hardware products bought by customers from Indonesia?"
    res = link_schema(big_ctx, question, threshold_tables=8, max_tables=6, fk_hops=1)

    assert res.was_pruned is True
    assert res.total_tables == 20
    assert len(res.selected_tables) <= 6

    selected_lower = {t.lower() for t in res.selected_tables}
    assert "customers" in selected_lower
    assert "products" in selected_lower
    assert "orders" in selected_lower
    assert "order_items" in selected_lower

    # Verify pruned SQLite context executes real 4-table analytical join cleanly
    query = (
        "SELECT c.full_name, SUM(oi.quantity * p.price) AS spend "
        "FROM customers c "
        "JOIN orders o ON c.customer_id = o.customer_id "
        "JOIN order_items oi ON o.order_id = oi.order_id "
        "JOIN products p ON oi.product_id = p.product_id "
        "WHERE c.country = 'Indonesia' AND p.category = 'Hardware' "
        "GROUP BY c.full_name;"
    )
    exec_res = execute_sql_in_memory(res.pruned_context, query)
    assert exec_res.success is True
    assert exec_res.rows == [("Ayu Pratama", 5000.0)]
