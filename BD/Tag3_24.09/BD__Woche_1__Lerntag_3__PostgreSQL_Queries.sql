-- dvdrental_sample_queries.sql

-- =========================
-- Datentypen 
-- =========================

-- Typdefinition
CREATE TYPE adresse AS (
    strasse TEXT,
    plz TEXT,
    ort TEXT
);

-- Tabelle, die diesen Typ verwendet
CREATE TABLE kunden (
    id SERIAL PRIMARY KEY,
    name TEXT,
    kontaktadresse adresse
);

-- Datensatz einfügen
INSERT INTO kunden (name, kontaktadresse)
VALUES (
    'Schmidt GmbH',
    ('Musterstraße 42', '10117', 'Berlin')
);

-- Abfrage eines Teilfelds
SELECT (kontaktadresse).ort FROM kunden;


-- Typdefinition
CREATE TYPE status AS ENUM ('aktiv', 'inaktiv', 'gelöscht');

-- Tabelle, die diesen Typ verwendet
CREATE TABLE mitarbeiter (
    id SERIAL PRIMARY KEY,
    name TEXT,
    beschaeftigungsstatus status
);

-- Erlaubte Werte einfügen
INSERT INTO mitarbeiter (name, beschaeftigungsstatus)
VALUES ('Anna Meier', 'aktiv'), ('Jan Müller', 'inaktiv');


-- Domain-Definition
CREATE DOMAIN positive_int AS INTEGER CHECK (VALUE > 0);

-- Tabelle, die diesen Domänen-Typ verwendet
CREATE TABLE produkte (
    id SERIAL PRIMARY KEY,
    name TEXT,
    vorrat positive_int
);

-- Erlaubter Wert
INSERT INTO produkte (name, vorrat) VALUES ('USB-Stick', 50);

-- Fehlversuch (negativer Wert)
INSERT INTO produkte (name, vorrat) VALUES ('Festplatte', 0);

-- IBAN-Domain: Mindestens 15 Zeichen, beginnt mit 2 Buchstaben, restlich Ziffern
CREATE DOMAIN iban AS
  TEXT
  CHECK (
    VALUE ~* '^[A-Z]{2}[0-9A-Z]{13,30}$'
    AND LENGTH(VALUE) >= 15
    AND LENGTH(VALUE) <= 34
);

-- Beispiel für Tabelle:
CREATE TABLE bankkonten (
  id SERIAL PRIMARY KEY,
  inhaber TEXT,
  iban iban
);

-- Erlaubter IBAN
INSERT INTO bankkonten (inhaber, iban)
VALUES ('Max Mustermann', 'DE89370400440532013000');

-- Fehlversuch: Falsches Format
INSERT INTO bankkonten (inhaber, iban)
VALUES ('Lisa Meier', '123456789'); -- FEHLER

-- Telefonnummer-Domain: Eingehende Nummer mit oder ohne Lücken, + oder 00, ggf. in Klammern
CREATE DOMAIN telefonnummer AS
  TEXT
  CHECK (
    (
      -- Eingehende Nummer (z.B. +49 89 1234567)
      VALUE ~ '^\+[0-9]+[- /0-9]*'
    ) OR (
      -- Deutsche Rufnummer (z.B. 089 1234567)
      VALUE ~ '^0[1-9][0-9]{2,20}$'
    )
  );

-- Beispiel für Tabelle:
CREATE TABLE kontaktpersonen (
  id SERIAL PRIMARY KEY,
  name TEXT,
  telefon telefonnummer
);

-- Erlaubte Werte
INSERT INTO kontaktpersonen (name, telefon)
VALUES ('Alex Müller', '089 1234567'),
       ('Maria Fischer', '+49 30 98765432');

-- Fehlversuch: Falsch
INSERT INTO kontaktpersonen (name, telefon)
VALUES ('Peter Schmidt', '1234'); -- FEHLER


-- =========================
-- Subqueries 
-- =========================

-- Find all films that have been rented at least once
SELECT film_id, title
FROM film
WHERE film_id IN (
    SELECT inventory.film_id
    FROM rental, inventory
    WHERE rental.inventory_id = inventory.inventory_id
);

-- List customers who have made at least one payment
SELECT customer_id, first_name, last_name
FROM customer
WHERE EXISTS (
    SELECT 1
    FROM payment
    WHERE payment.customer_id = customer.customer_id
);

-- Show each customer's total payment amount
SELECT customer_id, first_name, last_name,
    (SELECT SUM(amount) FROM payment WHERE payment.customer_id = customer.customer_id) AS total_paid
FROM customer
ORDER BY
    total_paid DESC
LIMIT 7;

-- =========================
-- Case 
-- =========================

-- 3. CASE (Searched CASE)
-- Gibt den Filmtitel und eine Preiskategorie basierend auf der rental_rate zurück
SELECT title,
       rental_rate,
       CASE
           WHEN rental_rate < 1 THEN 'Cheap'
           WHEN rental_rate BETWEEN 1 AND 3 THEN 'Standard'
           ELSE 'Expensive'
       END AS price_category
FROM film;

-- 4. CASE (Searched CASE, mit mehreren Bedingungen)
-- Zeigt Kunden-IDs und ein Label, ob der Kunde aktiv ist und ob er Zahlungen geleistet hat
SELECT c.customer_id,
       c.first_name,
       c.last_name,
       CASE
           WHEN c.active = 1 AND EXISTS (
               SELECT 1 FROM payment p WHERE p.customer_id = c.customer_id
           ) THEN 'Active with Payments'
           WHEN c.active = 1 THEN 'Active, No Payments'
           ELSE 'Inactive'
       END AS customer_status
FROM customer c;


-- =========================
-- Datumfunktionen 
-- =========================

-- 1. Aktuelles Datum und Zeit anzeigen
SELECT CURRENT_DATE AS today, NOW() AS current_timestamp;

-- 2. Filme, die am 2005-05-26 ausgeliehen wurden
SELECT r.rental_id, f.title, r.rental_date
FROM rental r
JOIN inventory i ON r.inventory_id = i.inventory_id
JOIN film f ON i.film_id = f.film_id
WHERE r.rental_date::date = '2005-05-26'::DATE;

-- 3. Anzahl der Ausleihen pro Tag
SELECT rental_date::date AS day, COUNT(*) AS rentals
FROM rental
GROUP BY rental_date::date
ORDER BY day DESC;

-- 4. Kunden, deren letzter Verleih älter als 1 Jahr ist
SELECT c.customer_id, c.first_name, c.last_name, MAX(r.rental_date) AS last_rental
FROM customer c
JOIN rental r ON c.customer_id = r.customer_id
GROUP BY c.customer_id, c.first_name, c.last_name
HAVING MAX(r.rental_date) < (CURRENT_DATE - INTERVAL '1 year');

-- 5. Zahlungen im aktuellen Monat
SELECT payment_id, customer_id, amount, payment_date
FROM payment
WHERE DATE_TRUNC('month', payment_date) = DATE_TRUNC('month', CURRENT_DATE);

-- 6. Altersberechnung eines Films (in Jahren)
SELECT title, release_year, EXTRACT(YEAR FROM CURRENT_DATE) - release_year AS film_age
FROM film;

-- 7. Ausleihen, die länger als 7 Tage offen sind
SELECT r.rental_id, c.first_name, c.last_name, r.rental_date
FROM rental r
JOIN customer c ON r.customer_id = c.customer_id
WHERE r.return_date IS NULL
  AND r.rental_date < (CURRENT_DATE - INTERVAL '7 days');

-- 8. Formatierte Anzeige von Datumswerten
SELECT rental_id, TO_CHAR(rental_date, 'DD.MM.YYYY HH24:MI') AS rental_datetime
FROM rental
ORDER BY rental_date DESC
LIMIT 10;
