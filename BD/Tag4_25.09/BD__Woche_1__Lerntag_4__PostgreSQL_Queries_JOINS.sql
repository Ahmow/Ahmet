-- Database

-- Create tables
CREATE TABLE IF NOT EXISTS product_a(
prod_id INT PRIMARY KEY NOT NULL,
prod_name VARCHAR(150) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_b(
sales_id INT PRIMARY KEY NOT NULL UNIQUE,
amount INT NOT NULL,
prod_name VARCHAR(150) NOT NULL
);

-- Insert data
INSERT INTO product_a(prod_id, prod_name)
VALUES
  (1, 'ipad'),
  (2, 'iphone'),
  (3, 'macbook'),
  (4, 'airpod'),
  (5, 'fitbit'),
  (6, 'applewatch');

INSERT INTO sales_b(sales_id, amount, prod_name)
VALUES
  (64, 500, 'ipad'),
  (74, 900, 'macbook'),
  (88, 1100, 'iphone'),
  (95, 200, 'fitbit'),
  (28, 300, 'ipod'),
  (31, 40, 'charger');

-- INNER JOIN
SELECT prod_id, product_a.prod_name, amount 
FROM product_a 
INNER JOIN sales_b 
ON product_a.prod_name = sales_b.prod_name;

-- FULL OUTER JOIN
SELECT *
FROM product_a
FULL OUTER JOIN sales_b
ON product_a.prod_name = sales_b.prod_name;

-- LEFT JOIN
SELECT *
FROM product_a
LEFT OUTER JOIN sales_b
ON product_a.prod_name = sales_b.prod_name;

-- RIGHT JOIN
SELECT *
FROM product_a
RIGHT OUTER JOIN sales_b
ON product_a.prod_name = sales_b.prod_name;
