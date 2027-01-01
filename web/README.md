# Stockan — просмотр отчёта без Replit

Однократная настройка владельцем: Settings → Pages → Build and deployment → Source → GitHub Actions. Не нужно создавать новый workflow из шаблона. После слияния изменений запустите Daily Stock Analysis на main (validate_only выключен) либо дождитесь штатного запуска. Откройте Page URL из job Publish latest Stockan report. Стандартный адрес project site: https://sammdog.github.io/Stockan/ (если нет другого домена). Можно добавить ссылку на главный экран телефона.

При штатном отчёте публикуются только рыночные поля, перечисленные в tools/build_pages.py. Веб-страница публичная, но бюджет рассчитывается локально в браузере (Web Worker); сумма не хранится и не передаётся по сети. Торговая стратегия не менялась. Дата отчёта проверяется по МСК, блокировка trade_plan_block отключает расчёт. При сбое анализа сохраняется предыдущая опубликованная страница с её действительным timestamp. При сбое загрузки в Drive, но успешном архиве успешный отчёт всё равно может быть опубликован.

Drive и Replit пока сохранены как резерв. После проверки Pages можно остановить Replit.

Проверки: python -m unittest discover -s tests -p test_pages_report.py -v; node tests/test_allocator.mjs.
