
-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE (city IN ('Delhi', 'Pune'))
  AND (monthly_charges_inr BETWEEN 600 AND 900)
  AND (name LIKE 'A%')
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    (SUM(s.churned) * 100.0 / COUNT(s.subscriber_id)) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id ASC;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id ASC;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id ASC;


-- name: q05_set_operations
WITH billing_subs AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
),
router_subs AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        UNION ALL
        SELECT subscriber_id FROM router_subs
    )) AS n_union_all,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        UNION
        SELECT subscriber_id FROM router_subs
    )) AS n_union,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        INTERSECT
        SELECT subscriber_id FROM router_subs
    )) AS n_intersect,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        EXCEPT
        SELECT subscriber_id FROM router_subs
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing_tickets AS (
    SELECT ticket_id, subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
sub_avg AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM closed_billing_tickets
    GROUP BY subscriber_id
)
SELECT subscriber_id, n_tickets, avg_hours
FROM sub_avg
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing_tickets)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH city_charges AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
FROM city_charges
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
WITH usage_wide AS (
    SELECT
        subscriber_id,
        MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
        MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
        MAX(CASE WHEN month = '2026-08' THEN data_gb END) AS usage_aug_gb
    FROM monthly_usage
    GROUP BY subscriber_id
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    ROUND(((usage_oct_gb - usage_sep_gb) * 100.0) / usage_sep_gb, 2) AS usage_change_pct,
    ROUND((usage_oct_gb + usage_sep_gb + usage_aug_gb) / 3.0, 2) AS usage_3m_avg_gb
FROM usage_wide
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH q08_metrics AS (
    SELECT
        subscriber_id,
        ROUND(((usage_oct_gb - usage_sep_gb) * 100.0) / usage_sep_gb, 2) AS usage_change_pct,
        ROUND((usage_oct_gb + usage_sep_gb + usage_aug_gb) / 3.0, 2) AS usage_3m_avg_gb
    FROM (
        SELECT
            subscriber_id,
            MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
            MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
            MAX(CASE WHEN month = '2026-08' THEN data_gb END) AS usage_aug_gb
        FROM monthly_usage
        GROUP BY subscriber_id
    )
),
ticket_all AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
ticket_high AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    t.tickets_90d,
    t.avg_resolution_hours,
    th.high_priority_tickets,
    u.usage_change_pct,
    u.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p ON s.plan_id = p.plan_id
INNER JOIN q08_metrics u ON s.subscriber_id = u.subscriber_id
LEFT JOIN ticket_all t ON s.subscriber_id = t.subscriber_id
LEFT JOIN ticket_high th ON s.subscriber_id = th.subscriber_id
ORDER BY s.subscriber_id ASC;
