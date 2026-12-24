-- Where do hosts earn the most? Entire homes, by district or town, with at least 50 homes.
WITH by_area AS (
    SELECT
        area,
        count(*) AS homes,
        median(price) AS median_price,
        median(nights) AS median_nights,
        median(revenue) AS median_revenue
    FROM listings
    WHERE room_type = 'Entire home/apt'
    GROUP BY area
    HAVING count(*) >= 50
)
SELECT
    rank() OVER (ORDER BY median_revenue DESC) AS revenue_rank,
    rank() OVER (ORDER BY median_price DESC) AS price_rank,
    area, homes, round(median_price) AS median_price, round(median_nights) AS median_nights, round(median_revenue) AS median_revenue
FROM by_area
ORDER BY revenue_rank;
