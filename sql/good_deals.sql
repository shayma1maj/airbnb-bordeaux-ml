-- Which well rated homes are much cheaper than the similar ones? Same area, same type and same number of guests.
WITH compared AS (
    SELECT
        *,
        median(price) OVER similar_homes AS usual_price,
        count(*) OVER similar_homes AS similar_count
    FROM listings
    WINDOW similar_homes AS (PARTITION BY area, room_type, guests)
)
SELECT
    id, area, guests, round(price) AS price, round(usual_price) AS usual_price,
    round(100 * (price / usual_price - 1)) AS gap_percent, rating, recent_reviews
FROM compared
WHERE similar_count >= 20 AND rating >= 4.8 AND recent_reviews >= 20 AND price <= 0.6 * usual_price
ORDER BY gap_percent, recent_reviews DESC
LIMIT 10;
