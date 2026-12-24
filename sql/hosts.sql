-- Who holds the market? Hosts grouped by the number of entire homes they rent.
WITH hosts AS (
    SELECT host_id, count(*) AS homes, sum(revenue) AS revenue
    FROM listings
    WHERE room_type = 'Entire home/apt'
    GROUP BY host_id
),
grouped AS (
    SELECT
        CASE WHEN homes = 1 THEN '1 home' WHEN homes <= 4 THEN '2 to 4 homes' ELSE '5 homes or more' END AS host_size,
        count(*) AS hosts, sum(homes) AS homes, sum(revenue) AS revenue
    FROM hosts
    GROUP BY host_size
)
SELECT
    host_size, hosts,
    round(100.0 * hosts / sum(hosts) OVER (), 1) AS share_of_hosts,
    round(100.0 * homes / sum(homes) OVER (), 1) AS share_of_homes,
    round(100.0 * revenue / sum(revenue) OVER (), 1) AS share_of_revenue
FROM grouped
ORDER BY host_size;
