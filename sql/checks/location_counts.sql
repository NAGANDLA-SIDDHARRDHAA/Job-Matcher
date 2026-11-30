-- How many ACTIVE jobs have a location of the form "City, ST" (the only form a "City, ST" preference
-- can match exactly)? Read-only. Run:
--   Get-Content sql\checks\location_counts.sql | docker compose exec -T db psql -U jobmatcher -d jobmatcher
SELECT count(*) AS active_jobs,
       count(*) FILTER (WHERE location ~ '^\s*[^,]+?\s*,\s*[A-Za-z]{2}\s*$') AS city_st,
       count(*) FILTER (WHERE lower(trim(location)) = 'united states') AS country_only,
       count(*) FILTER (WHERE location IS NULL OR trim(location) = '') AS missing,
       count(*) FILTER (WHERE location !~ '^\s*[^,]+?\s*,\s*[A-Za-z]{2}\s*$'
                          AND lower(trim(location)) <> 'united states') AS other_forms
FROM jobs WHERE is_active;
-- Most common values that are neither "City, ST" nor "United States" (for example "Nashville Metropolitan Area"):
SELECT location, count(*) AS n FROM jobs
WHERE is_active AND location !~ '^\s*[^,]+?\s*,\s*[A-Za-z]{2}\s*$' AND lower(trim(location)) <> 'united states'
GROUP BY location ORDER BY n DESC, location LIMIT 10;
