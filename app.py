"""
AI Credit Decision Assistant — trilingual Streamlit MVP

Purpose:
The user enters personal loan, income and expense details.
The app automatically uses an embedded Uzbekistan macro-financial dataset to forecast
future economic context and estimate whether a loan may become burdensome across the
selected loan term.

Important:
- Not financial advice.
- Not a credit score.
- Not a bank decision system.
- Does not approve or reject credit.
- Estimates repayment burden / repayment pressure for responsible borrowing support.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Credit Decision Assistant",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CONSTANTS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR / "data_fw.xlsx"
MAIN_SHEET = "Final_Monthly_ML_Dataset"

PRESSURE_TO_NUM = {"Low": 0, "Medium": 1, "High": 2}
NUM_TO_PRESSURE = {0: "Low", 1: "Medium", 2: "High"}

FEATURE_COLUMNS = [
    "policy_rate_pct",
    "inflation_yoy_pct",
    "cpi_mom_pct",
    "nominal_wage_monthly_approx",
    "real_wage_growth_pct",
    "real_policy_rate_pct",
    "debt_burden_indicator_pct",
]

REQUIRED_COLUMNS = [
    "date",
    "policy_rate_pct",
    "inflation_yoy_pct",
    "cpi_mom_pct",
    "nominal_wage_monthly_approx",
    "real_wage_growth_pct",
    "real_policy_rate_pct",
    "debt_burden_indicator_pct",
    "repayment_pressure_level",
]

LANG_OPTIONS = {
    "English": "en",
    "Русский": "ru",
    "O'zbekcha": "uz",
}

TR = {
    "en": {
        "hero_title": "AI Credit Decision Assistant",
        "hero_subtitle": "Check whether a loan may become financially burdensome over 5, 10 or more years. Economic context is included automatically.",
        "lang_label": "Language",
        "intro_title": "What this tool does",
        "intro_text": "You enter your loan and budget details. The assistant automatically considers expected inflation, average salary dynamics and refinancing-rate trends in Uzbekistan. The result is a long-term repayment burden outlook, not a bank decision.",
        "loan_details": "1. Loan details",
        "loan_amount": "Loan amount",
        "annual_interest": "Annual interest rate (%)",
        "loan_term": "Loan term",
        "loan_start": "Expected loan start month",
        "term_months": "Calculated term",
        "financial_situation": "2. Your monthly financial situation",
        "monthly_income": "Monthly income / salary",
        "essential_expenses": "Essential monthly expenses",
        "existing_payments": "Existing loan payments per month",
        "current_balance": "Current available balance",
        "salary_day": "Salary day of month",
        "payment_day": "Payment due day of month",
        "future_assumptions": "3. Future income and expenses assumptions",
        "salary_projection": "How should your salary be projected?",
        "salary_follow_avg": "Follow expected average salary dynamics",
        "salary_fixed": "Use my own salary growth assumption",
        "salary_none": "Assume no salary growth",
        "salary_growth": "Your expected annual salary growth (%)",
        "expenses_inflation": "Let expenses grow with expected inflation",
        "context_auto_title": "Economic context is included automatically.",
        "context_auto_text": "The calculation internally considers expected inflation, average salary dynamics and refinancing-rate trends. You only need to enter your personal loan and budget details.",
        "run_button": "Analyse long-term repayment burden",
        "disclaimer_short": "Research MVP. Not financial advice, not a credit score, not a bank decision, and does not approve or reject credit applications.",
        "dataset_missing": "The embedded economic dataset was not found. Please place data_fw.xlsx in the same GitHub folder as app.py.",
        "income_error": "Monthly income must be greater than zero.",
        "result_title": "Future repayment outlook",
        "key_numbers": "Key numbers",
        "monthly_payment": "Monthly payment",
        "avg_pti": "Average payment-to-income",
        "max_debt": "Maximum total debt burden",
        "min_cash": "Lowest monthly cash after payment",
        "burden_distribution": "Burden distribution over the loan term",
        "low_months": "Low-burden months",
        "medium_months": "Medium-burden months",
        "high_months": "High-burden months",
        "forecast_title": "Forecast over the loan term",
        "forecast_caption": "The chart shows how payment pressure may change month by month during the selected loan term.",
        "economic_context": "Expected economic context used internally",
        "economic_context_note": "This section is shown only for transparency. The user does not need to understand macroeconomic variables to use the assistant. The system includes them automatically in the background.",
        "why_result": "Why this result?",
        "improve_result": "What could improve the result?",
        "monthly_table": "Monthly simulation table",
        "download_csv": "Download monthly simulation CSV",
        "low_burden": "Low burden",
        "medium_burden": "Medium burden",
        "high_burden": "High burden",
        "result_low_title": "The loan appears relatively manageable",
        "result_low_body": "Under the forecasted conditions, the loan is unlikely to create high pressure for most months. Still, monitor inflation, income stability and payment timing.",
        "result_medium_title": "The loan may create moderate pressure",
        "result_medium_body": "The loan may be manageable, but some months can create repayment pressure. Consider lowering the monthly payment, moving the payment date after salary, or keeping a larger buffer.",
        "result_high_title": "The loan may become highly burdensome",
        "result_high_body": "The forecast suggests that this loan may create high repayment pressure during the loan term. Consider reducing the amount, changing the terms, or postponing the loan until income becomes more stable.",
        "reason_payment_40": "Monthly payment is 40% or more of projected income",
        "reason_payment_25": "Monthly payment is 25–40% of projected income",
        "reason_debt_50": "Total debt burden is 50% or more of projected income",
        "reason_debt_35": "Total debt burden is 35–50% of projected income",
        "reason_cash_negative": "Monthly cash flow after expenses and loan payment is negative",
        "reason_cash_low": "Cash buffer after payment is below 10% of projected income",
        "reason_balance_negative": "Projected balance may become negative during the loan term",
        "reason_income_below_avg": "Projected income is below 80% of expected average salary",
        "reason_payment_before_salary": "Payment date comes before salary date",
        "reason_macro_high": "Expected economic context indicates high repayment pressure",
        "reason_macro_medium": "Expected economic context indicates medium repayment pressure",
        "reason_inflation_high": "Expected inflation is high",
        "improve_payment_date": "Move the payment date after the salary date to reduce timing pressure.",
        "improve_reduce_amount": "Reduce the loan amount or choose terms that lower the monthly payment.",
        "improve_avoid_debt": "Avoid taking additional loans while this credit is active.",
        "improve_buffer": "Increase the cash buffer before taking the loan or postpone the loan.",
        "improve_expenses": "Review fixed expenses because they take a large share of monthly income.",
        "improve_monitor": "Keep monitoring income stability, inflation and payment timing during the loan term.",
        "col_date": "Date",
        "col_month": "Loan month",
        "col_payment": "Monthly payment",
        "col_income": "Projected income",
        "col_expenses": "Projected expenses",
        "col_pti": "Payment-to-income %",
        "col_debt": "Total debt burden %",
        "col_cash": "Monthly cash after payment",
        "col_balance": "Projected balance",
        "col_inflation": "Expected inflation %",
        "col_rate": "Expected refinancing rate %",
        "col_avg_salary": "Expected average salary",
        "col_burden": "Predicted burden",
        "chart_pti": "Payment-to-income %",
        "chart_debt": "Total debt burden %",
        "chart_inflation": "Expected inflation %",
        "chart_rate": "Expected refinancing rate %",
        "chart_wage": "Expected real wage growth %",
        "research_disclaimer": "Research disclaimer. This MVP is created for dissertation demonstration purposes only. It is not financial advice, not a credit score, not a bank decision, and does not approve or reject credit applications. The forecast is model-based and should not be interpreted as an official economic forecast.",
        "loaded_ok": "Economic dataset loaded automatically",
        "loaded_period": "Historical period",
        "loaded_rows": "Rows",
    },
    "ru": {
        "hero_title": "AI Credit Decision Assistant",
        "hero_subtitle": "Проверьте, может ли кредит стать финансовой нагрузкой через 5, 10 или больше лет. Экономический контекст учитывается автоматически.",
        "lang_label": "Язык",
        "intro_title": "Что делает этот инструмент",
        "intro_text": "Вы вводите данные о кредите и бюджете. Ассистент автоматически учитывает ожидаемую инфляцию, динамику средней зарплаты и тренды ставки рефинансирования в Узбекистане. Результат — прогноз долгосрочной нагрузки, а не решение банка.",
        "loan_details": "1. Данные кредита",
        "loan_amount": "Сумма кредита",
        "annual_interest": "Годовая процентная ставка (%)",
        "loan_term": "Срок кредита",
        "loan_start": "Ожидаемый месяц начала кредита",
        "term_months": "Срок в месяцах",
        "financial_situation": "2. Ваша ежемесячная финансовая ситуация",
        "monthly_income": "Ежемесячный доход / зарплата",
        "essential_expenses": "Обязательные ежемесячные расходы",
        "existing_payments": "Текущие выплаты по кредитам в месяц",
        "current_balance": "Текущий доступный баланс",
        "salary_day": "День получения зарплаты",
        "payment_day": "День платежа по кредиту",
        "future_assumptions": "3. Предположения о доходах и расходах",
        "salary_projection": "Как прогнозировать вашу зарплату?",
        "salary_follow_avg": "Следовать ожидаемой динамике средней зарплаты",
        "salary_fixed": "Использовать моё предположение о росте зарплаты",
        "salary_none": "Считать, что зарплата не растёт",
        "salary_growth": "Ожидаемый годовой рост зарплаты (%)",
        "expenses_inflation": "Учитывать рост расходов из-за ожидаемой инфляции",
        "context_auto_title": "Экономический контекст учитывается автоматически.",
        "context_auto_text": "Расчёт внутри учитывает ожидаемую инфляцию, динамику средней зарплаты и тренды ставки рефинансирования. Вам нужно ввести только данные о кредите и бюджете.",
        "run_button": "Проанализировать долгосрочную нагрузку",
        "disclaimer_short": "Research MVP. Это не финансовый совет, не кредитный скоринг, не решение банка и не одобрение/отказ по кредиту.",
        "dataset_missing": "Встроенный экономический датасет не найден. Поместите data_fw.xlsx в ту же папку GitHub, где находится app.py.",
        "income_error": "Ежемесячный доход должен быть больше нуля.",
        "result_title": "Прогноз будущей нагрузки",
        "key_numbers": "Ключевые показатели",
        "monthly_payment": "Ежемесячный платёж",
        "avg_pti": "Средняя доля платежа от дохода",
        "max_debt": "Максимальная общая долговая нагрузка",
        "min_cash": "Минимальный остаток после платежа",
        "burden_distribution": "Распределение нагрузки за весь срок кредита",
        "low_months": "Месяцев с низкой нагрузкой",
        "medium_months": "Месяцев со средней нагрузкой",
        "high_months": "Месяцев с высокой нагрузкой",
        "forecast_title": "Прогноз за срок кредита",
        "forecast_caption": "График показывает, как платёжная нагрузка может меняться по месяцам в течение выбранного срока кредита.",
        "economic_context": "Ожидаемый экономический контекст, учтённый внутри",
        "economic_context_note": "Этот блок показан только для прозрачности. Пользователю не нужно разбираться в макроэкономических переменных: система учитывает их автоматически.",
        "why_result": "Почему такой результат?",
        "improve_result": "Что может улучшить результат?",
        "monthly_table": "Помесячная таблица симуляции",
        "download_csv": "Скачать CSV с помесячной симуляцией",
        "low_burden": "Низкая нагрузка",
        "medium_burden": "Средняя нагрузка",
        "high_burden": "Высокая нагрузка",
        "result_low_title": "Кредит выглядит относительно управляемым",
        "result_low_body": "При прогнозируемых условиях кредит, скорее всего, не будет создавать высокую нагрузку в большинстве месяцев. Но всё равно важно следить за инфляцией, стабильностью дохода и датой платежа.",
        "result_medium_title": "Кредит может создавать умеренную нагрузку",
        "result_medium_body": "Кредит может быть управляемым, но в отдельные месяцы нагрузка может вырасти. Стоит снизить ежемесячный платёж, перенести дату платежа после зарплаты или увеличить финансовый буфер.",
        "result_high_title": "Кредит может стать высокой нагрузкой",
        "result_high_body": "Прогноз показывает, что этот кредит может создать высокую нагрузку в течение срока. Рассмотрите уменьшение суммы, изменение условий или перенос кредита до более стабильного дохода.",
        "reason_payment_40": "Ежемесячный платёж составляет 40% или больше от прогнозного дохода",
        "reason_payment_25": "Ежемесячный платёж составляет 25–40% от прогнозного дохода",
        "reason_debt_50": "Общая долговая нагрузка составляет 50% или больше от прогнозного дохода",
        "reason_debt_35": "Общая долговая нагрузка составляет 35–50% от прогнозного дохода",
        "reason_cash_negative": "Денежный поток после расходов и платежа становится отрицательным",
        "reason_cash_low": "Остаток после платежа ниже 10% прогнозного дохода",
        "reason_balance_negative": "Прогнозный баланс может стать отрицательным в течение срока кредита",
        "reason_income_below_avg": "Прогнозный доход ниже 80% ожидаемой средней зарплаты",
        "reason_payment_before_salary": "Дата платежа раньше даты зарплаты",
        "reason_macro_high": "Ожидаемый экономический контекст указывает на высокое давление на выплату",
        "reason_macro_medium": "Ожидаемый экономический контекст указывает на среднее давление на выплату",
        "reason_inflation_high": "Ожидаемая инфляция высокая",
        "improve_payment_date": "Перенесите дату платежа после зарплаты, чтобы снизить риск по срокам.",
        "improve_reduce_amount": "Уменьшите сумму кредита или выберите условия с более низким ежемесячным платежом.",
        "improve_avoid_debt": "Не берите дополнительные кредиты, пока этот кредит активен.",
        "improve_buffer": "Увеличьте финансовый буфер перед взятием кредита или отложите кредит.",
        "improve_expenses": "Пересмотрите фиксированные расходы: они занимают большую долю дохода.",
        "improve_monitor": "Следите за стабильностью дохода, инфляцией и датой платежа в течение срока кредита.",
        "col_date": "Дата",
        "col_month": "Месяц кредита",
        "col_payment": "Ежемесячный платёж",
        "col_income": "Прогнозный доход",
        "col_expenses": "Прогнозные расходы",
        "col_pti": "Платёж / доход, %",
        "col_debt": "Общая долговая нагрузка, %",
        "col_cash": "Остаток за месяц после платежа",
        "col_balance": "Прогнозный баланс",
        "col_inflation": "Ожидаемая инфляция, %",
        "col_rate": "Ожидаемая ставка рефинансирования, %",
        "col_avg_salary": "Ожидаемая средняя зарплата",
        "col_burden": "Прогноз нагрузки",
        "chart_pti": "Платёж / доход, %",
        "chart_debt": "Общая долговая нагрузка, %",
        "chart_inflation": "Ожидаемая инфляция, %",
        "chart_rate": "Ожидаемая ставка рефинансирования, %",
        "chart_wage": "Ожидаемый реальный рост зарплаты, %",
        "research_disclaimer": "Research disclaimer. Этот MVP создан только для демонстрации в рамках диссертации. Это не финансовый совет, не кредитный скоринг, не решение банка и не одобрение/отказ по кредиту. Прогноз является модельной оценкой и не должен трактоваться как официальный экономический прогноз.",
        "loaded_ok": "Экономический датасет загружен автоматически",
        "loaded_period": "Исторический период",
        "loaded_rows": "Строк",
    },
    "uz": {
        "hero_title": "AI Credit Decision Assistant",
        "hero_subtitle": "Kredit 5, 10 yoki undan ko'proq yil davomida moliyaviy yuk bo'lishi mumkinmi — tekshiring. Iqtisodiy kontekst avtomatik hisobga olinadi.",
        "lang_label": "Til",
        "intro_title": "Bu vosita nima qiladi",
        "intro_text": "Siz kredit va byudjet ma'lumotlarini kiritasiz. Assistent O'zbekistondagi kutilayotgan inflyatsiya, o'rtacha ish haqi dinamikasi va qayta moliyalash stavkasi trendlarini avtomatik hisobga oladi. Natija — uzoq muddatli to'lov yuklamasi prognozi, bank qarori emas.",
        "loan_details": "1. Kredit ma'lumotlari",
        "loan_amount": "Kredit miqdori",
        "annual_interest": "Yillik foiz stavkasi (%)",
        "loan_term": "Kredit muddati",
        "loan_start": "Kredit boshlanish oyi",
        "term_months": "Hisoblangan muddat",
        "financial_situation": "2. Oylik moliyaviy holatingiz",
        "monthly_income": "Oylik daromad / ish haqi",
        "essential_expenses": "Majburiy oylik xarajatlar",
        "existing_payments": "Mavjud kredit to'lovlari / oy",
        "current_balance": "Joriy mavjud balans",
        "salary_day": "Ish haqi keladigan kun",
        "payment_day": "Kredit to'lovi kuni",
        "future_assumptions": "3. Kelajakdagi daromad va xarajat taxminlari",
        "salary_projection": "Ish haqingiz qanday prognoz qilinsin?",
        "salary_follow_avg": "Kutilayotgan o'rtacha ish haqi dinamikasiga ergashsin",
        "salary_fixed": "Mening ish haqi o'sishi taxminimdan foydalanish",
        "salary_none": "Ish haqi o'smaydi deb hisoblash",
        "salary_growth": "Kutilayotgan yillik ish haqi o'sishi (%)",
        "expenses_inflation": "Xarajatlar kutilayotgan inflyatsiya bilan o'ssin",
        "context_auto_title": "Iqtisodiy kontekst avtomatik hisobga olinadi.",
        "context_auto_text": "Hisob-kitob ichki tomonda kutilayotgan inflyatsiya, o'rtacha ish haqi dinamikasi va qayta moliyalash stavkasi trendlarini hisobga oladi. Siz faqat kredit va byudjet ma'lumotlarini kiritasiz.",
        "run_button": "Uzoq muddatli to'lov yuklamasini tahlil qilish",
        "disclaimer_short": "Research MVP. Bu moliyaviy maslahat, kredit skoringi yoki bank qarori emas; kreditni tasdiqlamaydi yoki rad etmaydi.",
        "dataset_missing": "Ichki iqtisodiy dataset topilmadi. data_fw.xlsx faylini app.py bilan bir xil GitHub papkasiga joylashtiring.",
        "income_error": "Oylik daromad noldan katta bo'lishi kerak.",
        "result_title": "Kelajakdagi to'lov yuklamasi prognozi",
        "key_numbers": "Asosiy ko'rsatkichlar",
        "monthly_payment": "Oylik to'lov",
        "avg_pti": "O'rtacha to'lov/daromad ulushi",
        "max_debt": "Maksimal umumiy qarz yuklamasi",
        "min_cash": "To'lovdan keyingi eng past oylik qoldiq",
        "burden_distribution": "Kredit muddati bo'yicha yuklama taqsimoti",
        "low_months": "Past yuklamali oylar",
        "medium_months": "O'rtacha yuklamali oylar",
        "high_months": "Yuqori yuklamali oylar",
        "forecast_title": "Kredit muddati bo'yicha prognoz",
        "forecast_caption": "Grafik tanlangan kredit muddati davomida to'lov bosimi oyma-oy qanday o'zgarishi mumkinligini ko'rsatadi.",
        "economic_context": "Ichkarida hisobga olingan kutilayotgan iqtisodiy kontekst",
        "economic_context_note": "Bu bo'lim faqat shaffoflik uchun ko'rsatiladi. Foydalanuvchi makroiqtisodiy ko'rsatkichlarni tushunishi shart emas: tizim ularni avtomatik hisobga oladi.",
        "why_result": "Nega bunday natija?",
        "improve_result": "Natijani nima yaxshilashi mumkin?",
        "monthly_table": "Oyma-oy simulyatsiya jadvali",
        "download_csv": "Oyma-oy simulyatsiya CSV faylini yuklab olish",
        "low_burden": "Past yuklama",
        "medium_burden": "O'rtacha yuklama",
        "high_burden": "Yuqori yuklama",
        "result_low_title": "Kredit nisbatan boshqariladigan ko'rinadi",
        "result_low_body": "Prognoz qilingan sharoitlarda kredit aksariyat oylarda yuqori bosim yaratmasligi mumkin. Baribir inflyatsiya, daromad barqarorligi va to'lov sanasini kuzatib boring.",
        "result_medium_title": "Kredit o'rtacha bosim yaratishi mumkin",
        "result_medium_body": "Kredit boshqarilishi mumkin, ammo ayrim oylar to'lov bosimini oshirishi mumkin. Oylik to'lovni kamaytirish, to'lov sanasini ish haqidan keyinga ko'chirish yoki katta bufer saqlashni ko'rib chiqing.",
        "result_high_title": "Kredit yuqori yuklamaga aylanishi mumkin",
        "result_high_body": "Prognoz bu kredit muddat davomida yuqori to'lov bosimi yaratishi mumkinligini ko'rsatadi. Miqdorni kamaytirish, shartlarni o'zgartirish yoki daromad barqarorlashguncha kechiktirishni ko'rib chiqing.",
        "reason_payment_40": "Oylik to'lov prognoz daromadining 40% yoki undan ko'prog'ini tashkil qiladi",
        "reason_payment_25": "Oylik to'lov prognoz daromadining 25–40% qismini tashkil qiladi",
        "reason_debt_50": "Umumiy qarz yuklamasi prognoz daromadining 50% yoki undan ko'prog'ini tashkil qiladi",
        "reason_debt_35": "Umumiy qarz yuklamasi prognoz daromadining 35–50% qismini tashkil qiladi",
        "reason_cash_negative": "Xarajatlar va kredit to'lovidan keyingi oylik pul oqimi manfiy",
        "reason_cash_low": "To'lovdan keyingi pul buferi prognoz daromadining 10% dan past",
        "reason_balance_negative": "Prognoz balans kredit muddati davomida manfiy bo'lishi mumkin",
        "reason_income_below_avg": "Prognoz daromad kutilayotgan o'rtacha ish haqining 80% dan past",
        "reason_payment_before_salary": "To'lov sanasi ish haqi sanasidan oldin",
        "reason_macro_high": "Kutilayotgan iqtisodiy kontekst yuqori to'lov bosimini ko'rsatadi",
        "reason_macro_medium": "Kutilayotgan iqtisodiy kontekst o'rtacha to'lov bosimini ko'rsatadi",
        "reason_inflation_high": "Kutilayotgan inflyatsiya yuqori",
        "improve_payment_date": "To'lov sanasini ish haqi sanasidan keyinga ko'chiring — bu muddat bosimini kamaytiradi.",
        "improve_reduce_amount": "Kredit miqdorini kamaytiring yoki oylik to'lovni pasaytiradigan shartlarni tanlang.",
        "improve_avoid_debt": "Ushbu kredit faol bo'lganda qo'shimcha kreditlar olmang.",
        "improve_buffer": "Kredit olishdan oldin pul buferini oshiring yoki kreditni kechiktiring.",
        "improve_expenses": "Doimiy xarajatlarni qayta ko'rib chiqing: ular daromadning katta qismini egallaydi.",
        "improve_monitor": "Kredit muddati davomida daromad barqarorligi, inflyatsiya va to'lov sanasini kuzatib boring.",
        "col_date": "Sana",
        "col_month": "Kredit oyi",
        "col_payment": "Oylik to'lov",
        "col_income": "Prognoz daromad",
        "col_expenses": "Prognoz xarajatlar",
        "col_pti": "To'lov/daromad, %",
        "col_debt": "Umumiy qarz yuklamasi, %",
        "col_cash": "To'lovdan keyingi oylik qoldiq",
        "col_balance": "Prognoz balans",
        "col_inflation": "Kutilayotgan inflyatsiya, %",
        "col_rate": "Kutilayotgan qayta moliyalash stavkasi, %",
        "col_avg_salary": "Kutilayotgan o'rtacha ish haqi",
        "col_burden": "Prognoz yuklama",
        "chart_pti": "To'lov/daromad, %",
        "chart_debt": "Umumiy qarz yuklamasi, %",
        "chart_inflation": "Kutilayotgan inflyatsiya, %",
        "chart_rate": "Kutilayotgan qayta moliyalash stavkasi, %",
        "chart_wage": "Kutilayotgan real ish haqi o'sishi, %",
        "research_disclaimer": "Research disclaimer. Bu MVP faqat dissertatsiya namoyishi uchun yaratilgan. Bu moliyaviy maslahat, kredit skoringi yoki bank qarori emas va kreditni tasdiqlamaydi/rad etmaydi. Prognoz modelga asoslangan va rasmiy iqtisodiy prognoz sifatida talqin qilinmasligi kerak.",
        "loaded_ok": "Iqtisodiy dataset avtomatik yuklandi",
        "loaded_period": "Tarixiy davr",
        "loaded_rows": "Qatorlar",
    },
}

# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
<style>
.main > .block-container {
    max-width: 1120px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 55%, #60a5fa 100%);
    border-radius: 26px;
    padding: 30px 34px;
    color: white;
    margin-bottom: 20px;
}
.hero h1 {font-size: 2rem; font-weight: 850; margin: 0 0 8px 0; letter-spacing: -0.04em;}
.hero p {margin: 0; opacity: 0.93; font-size: 1rem; max-width: 870px;}
.soft-card {background: #ffffff; border: 1px solid #e2e8f0; border-radius: 20px; padding: 20px 22px; box-shadow: 0 4px 18px rgba(15,23,42,0.055);}
.info-box {background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 18px; padding: 16px 18px; color: #1e3a8a;}
.green-box {background: #ecfdf5; border: 1px solid #6ee7b7; border-radius: 18px; padding: 16px 18px; color: #065f46;}
.warning-box {background: #fffbeb; border: 1px solid #fcd34d; border-radius: 18px; padding: 16px 18px; color: #92400e;}
.danger-box {background: #fef2f2; border: 1px solid #fca5a5; border-radius: 18px; padding: 16px 18px; color: #991b1b;}
.disclaimer {background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 14px; padding: 14px 16px; font-size: 0.86rem; color: #475569;}
.low-pill, .medium-pill, .high-pill {display: inline-block; padding: 7px 16px; border-radius: 999px; font-weight: 800; font-size: 0.95rem;}
.low-pill {background: #ecfdf5; color: #047857; border: 1px solid #6ee7b7;}
.medium-pill {background: #fffbeb; color: #b45309; border: 1px solid #fcd34d;}
.high-pill {background: #fef2f2; color: #b91c1c; border: 1px solid #fca5a5;}
.metric-label {color:#64748b; font-size:0.85rem; font-weight:650; margin-bottom:0.2rem;}
.metric-value {color:#0f172a; font-size:1.35rem; font-weight:850; letter-spacing:-0.03em;}
.small-muted {color:#64748b; font-size:0.85rem;}
hr {margin-top: 1.5rem; margin-bottom: 1.5rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# TRANSLATION HELPERS
# ============================================================

selected_lang_label = st.sidebar.radio(
    "Language / Язык / Til",
    list(LANG_OPTIONS.keys()),
    horizontal=False,
)
LANG = LANG_OPTIONS[selected_lang_label]


def t(key: str) -> str:
    return TR.get(LANG, TR["en"]).get(key, TR["en"].get(key, key))


def pressure_display(level: str) -> str:
    return {
        "Low": t("low_burden"),
        "Medium": t("medium_burden"),
        "High": t("high_burden"),
    }.get(level, level)

# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class UserInput:
    loan_amount: float
    annual_interest_rate_pct: float
    loan_term_months: int
    monthly_income: float
    essential_expenses: float
    existing_loan_payments: float
    current_balance: float
    salary_day: int
    payment_due_day: int
    loan_start_date: pd.Timestamp
    salary_growth_mode: str
    expected_annual_salary_growth_pct: float
    expenses_grow_with_inflation: bool

# ============================================================
# GENERIC HELPERS
# ============================================================

def fmt_uzs(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:,.0f}".replace(",", " ") + " UZS"


def fmt_pct(value: float | int | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}%"


def annuity_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    if principal <= 0 or months <= 0:
        return 0.0
    monthly_rate = annual_rate_pct / 100 / 12
    if monthly_rate == 0:
        return principal / months
    return principal * monthly_rate * (1 + monthly_rate) ** months / ((1 + monthly_rate) ** months - 1)


def pressure_badge(level: str) -> str:
    css = {"Low": "low-pill", "Medium": "medium-pill", "High": "high-pill"}.get(level, "medium-pill")
    return f'<span class="{css}">{pressure_display(level)}</span>'


def simple_metric(label: str, value: str):
    st.markdown(
        f"""
<div class="soft-card">
  <div class="metric-label">{label}</div>
  <div class="metric-value">{value}</div>
</div>
""",
        unsafe_allow_html=True,
    )

# ============================================================
# DATA LOADING — AUTOMATIC, NO USER UPLOAD
# ============================================================

@st.cache_data(show_spinner=False)
def load_macro_dataset() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(t("dataset_missing"))

    xls = pd.ExcelFile(DATA_FILE)
    sheet = MAIN_SHEET if MAIN_SHEET in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"The embedded macro dataset is missing required columns: {missing}")

    df = df.dropna(how="all").copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["repayment_pressure_level"] = df["repayment_pressure_level"].astype(str).str.strip()
    df = df[df["repayment_pressure_level"].isin(["Low", "Medium", "High"])].copy()
    df["pressure_numeric"] = df["repayment_pressure_level"].map(PRESSURE_TO_NUM)

    if "year" not in df.columns:
        df["year"] = df["date"].dt.year
    if "month" not in df.columns:
        df["month"] = df["date"].dt.month

    return df.reset_index(drop=True)

# ============================================================
# EXPLAINABLE MACRO PRESSURE CLASSIFICATION
# ============================================================

def classify_macro_pressure(row: pd.Series | dict) -> str:
    inflation = float(row.get("inflation_yoy_pct", 0))
    real_wage_growth = float(row.get("real_wage_growth_pct", 0))
    real_policy_rate = float(row.get("real_policy_rate_pct", 0))

    if inflation > 11.95:
        return "High"
    if real_wage_growth > 10.28:
        return "Low"
    if real_policy_rate <= -0.35:
        return "High"
    if inflation <= 6.62:
        return "Low"
    return "Medium"

# ============================================================
# FORECASTING
# ============================================================

def damped_linear_forecast(series: pd.Series, horizon: int, lower: float | None = None, upper: float | None = None) -> np.ndarray:
    clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
    if clean.empty:
        return np.zeros(horizon)

    window = clean.tail(min(36, len(clean))).reset_index(drop=True)
    last_value = float(window.iloc[-1])

    if len(window) >= 6:
        x = np.arange(len(window))
        try:
            slope, _ = np.polyfit(x, window.values, 1)
        except Exception:
            slope = 0.0
    else:
        slope = 0.0

    slope *= 0.35
    forecast = np.array([last_value + slope * (i + 1) for i in range(horizon)], dtype=float)

    if lower is not None:
        forecast = np.maximum(forecast, lower)
    if upper is not None:
        forecast = np.minimum(forecast, upper)
    return forecast


def forecast_average_salary(series: pd.Series, horizon: int) -> np.ndarray:
    clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
    if clean.empty:
        return np.ones(horizon)

    recent_growth = clean.pct_change().tail(24).replace([np.inf, -np.inf], np.nan).dropna()
    monthly_growth = float(recent_growth.median()) if not recent_growth.empty else 0.005
    monthly_growth = float(np.clip(monthly_growth, 0.001, 0.018))

    values = []
    current = float(clean.iloc[-1])
    for _ in range(horizon):
        current *= (1 + monthly_growth)
        values.append(current)
    return np.array(values)


def build_macro_forecast(df: pd.DataFrame, start_date: pd.Timestamp, horizon_months: int) -> pd.DataFrame:
    start_date = pd.to_datetime(start_date).to_period("M").to_timestamp()
    end_date = start_date + pd.DateOffset(months=horizon_months - 1)
    last_date = df["date"].max().to_period("M").to_timestamp()

    future_frames = []
    if end_date > last_date:
        future_start = last_date + pd.DateOffset(months=1)
        future_dates = pd.date_range(start=future_start, end=end_date, freq="MS")
        full_horizon = len(future_dates)

        future = pd.DataFrame({"date": future_dates})
        future["policy_rate_pct"] = damped_linear_forecast(df["policy_rate_pct"], full_horizon, lower=0, upper=40)
        future["inflation_yoy_pct"] = damped_linear_forecast(df["inflation_yoy_pct"], full_horizon, lower=0, upper=50)
        future["cpi_mom_pct"] = damped_linear_forecast(df["cpi_mom_pct"], full_horizon, lower=-5, upper=10)
        future["nominal_wage_monthly_approx"] = forecast_average_salary(df["nominal_wage_monthly_approx"], full_horizon)
        future["debt_burden_indicator_pct"] = damped_linear_forecast(df["debt_burden_indicator_pct"], full_horizon, lower=0, upper=100)
        future_frames.append(future)

    historical = df[[
        "date", "policy_rate_pct", "inflation_yoy_pct", "cpi_mom_pct",
        "nominal_wage_monthly_approx", "debt_burden_indicator_pct",
    ]].copy()

    combined = pd.concat([historical] + future_frames, ignore_index=True).sort_values("date")
    combined["nominal_wage_yoy_growth_pct"] = combined["nominal_wage_monthly_approx"].pct_change(12) * 100
    combined["real_wage_growth_pct"] = combined["nominal_wage_yoy_growth_pct"] - combined["inflation_yoy_pct"]
    combined["real_policy_rate_pct"] = combined["policy_rate_pct"] - combined["inflation_yoy_pct"]

    last_real_wage = float(df["real_wage_growth_pct"].dropna().iloc[-1])
    combined["real_wage_growth_pct"] = combined["real_wage_growth_pct"].fillna(last_real_wage)
    combined["real_policy_rate_pct"] = combined["real_policy_rate_pct"].fillna(combined["policy_rate_pct"] - combined["inflation_yoy_pct"])

    combined["year"] = combined["date"].dt.year
    combined["month"] = combined["date"].dt.month
    combined["predicted_macro_pressure"] = combined.apply(classify_macro_pressure, axis=1)
    combined["macro_pressure_numeric"] = combined["predicted_macro_pressure"].map(PRESSURE_TO_NUM)

    loan_forecast = combined[(combined["date"] >= start_date) & (combined["date"] <= end_date)].copy()
    loan_forecast = loan_forecast.head(horizon_months).copy()
    loan_forecast["loan_month"] = np.arange(1, len(loan_forecast) + 1)
    return loan_forecast.reset_index(drop=True)

# ============================================================
# USER LOAN SIMULATION
# ============================================================

def simulate_user_loan_burden(user: UserInput, macro_forecast: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly_payment = annuity_payment(user.loan_amount, user.annual_interest_rate_pct, user.loan_term_months)

    rows = []
    projected_income = float(user.monthly_income)
    projected_expenses = float(user.essential_expenses)
    projected_balance = float(user.current_balance)
    previous_avg_salary = float(macro_forecast["nominal_wage_monthly_approx"].iloc[0])
    fixed_monthly_salary_growth = (1 + user.expected_annual_salary_growth_pct / 100) ** (1 / 12) - 1

    for _, row in macro_forecast.iterrows():
        loan_month = int(row["loan_month"])

        if loan_month == 1:
            projected_income = float(user.monthly_income)
            projected_expenses = float(user.essential_expenses)
        else:
            if user.salary_growth_mode == t("salary_follow_avg"):
                current_avg_salary = float(row["nominal_wage_monthly_approx"])
                avg_growth = (current_avg_salary / previous_avg_salary) - 1 if previous_avg_salary > 0 else 0
                avg_growth = float(np.clip(avg_growth, -0.02, 0.03))
                projected_income *= (1 + avg_growth)
                previous_avg_salary = current_avg_salary
            elif user.salary_growth_mode == t("salary_fixed"):
                projected_income *= (1 + fixed_monthly_salary_growth)

            if user.expenses_grow_with_inflation:
                monthly_cpi = float(row["cpi_mom_pct"]) / 100
                monthly_cpi = float(np.clip(monthly_cpi, -0.03, 0.05))
                projected_expenses *= (1 + monthly_cpi)

        payment_to_income_ratio = monthly_payment / projected_income if projected_income > 0 else np.nan
        total_debt_burden_ratio = (monthly_payment + user.existing_loan_payments) / projected_income if projected_income > 0 else np.nan
        monthly_cash_flow_after_payment = projected_income - projected_expenses - user.existing_loan_payments - monthly_payment
        projected_balance += monthly_cash_flow_after_payment
        income_vs_average_salary = projected_income / float(row["nominal_wage_monthly_approx"])
        payment_before_salary = user.payment_due_day < user.salary_day
        macro_pressure = row["predicted_macro_pressure"]

        score = 0
        reason_keys = []

        if payment_to_income_ratio >= 0.40:
            score += 2
            reason_keys.append("reason_payment_40")
        elif payment_to_income_ratio >= 0.25:
            score += 1
            reason_keys.append("reason_payment_25")

        if total_debt_burden_ratio >= 0.50:
            score += 2
            reason_keys.append("reason_debt_50")
        elif total_debt_burden_ratio >= 0.35:
            score += 1
            reason_keys.append("reason_debt_35")

        if monthly_cash_flow_after_payment < 0:
            score += 2
            reason_keys.append("reason_cash_negative")
        elif monthly_cash_flow_after_payment < projected_income * 0.10:
            score += 1
            reason_keys.append("reason_cash_low")

        if projected_balance < 0:
            score += 1
            reason_keys.append("reason_balance_negative")

        if income_vs_average_salary < 0.80:
            score += 1
            reason_keys.append("reason_income_below_avg")

        if payment_before_salary:
            score += 1
            reason_keys.append("reason_payment_before_salary")

        if macro_pressure == "High":
            score += 2
            reason_keys.append("reason_macro_high")
        elif macro_pressure == "Medium":
            score += 1
            reason_keys.append("reason_macro_medium")

        if float(row["inflation_yoy_pct"]) >= 12:
            score += 1
            reason_keys.append("reason_inflation_high")

        if score <= 2:
            final_burden = "Low"
        elif score <= 4:
            final_burden = "Medium"
        else:
            final_burden = "High"

        rows.append({
            "date": row["date"],
            "loan_month": loan_month,
            "monthly_payment": monthly_payment,
            "projected_user_income": projected_income,
            "projected_essential_expenses": projected_expenses,
            "existing_loan_payments": user.existing_loan_payments,
            "payment_to_income_ratio": payment_to_income_ratio,
            "payment_to_income_pct": payment_to_income_ratio * 100,
            "total_debt_burden_ratio": total_debt_burden_ratio,
            "total_debt_burden_pct": total_debt_burden_ratio * 100,
            "monthly_cash_flow_after_payment": monthly_cash_flow_after_payment,
            "projected_balance_after_payment": projected_balance,
            "income_vs_average_salary": income_vs_average_salary,
            "payment_before_salary": payment_before_salary,
            "expected_inflation_yoy_pct": row["inflation_yoy_pct"],
            "expected_refinancing_rate_pct": row["policy_rate_pct"],
            "expected_average_salary": row["nominal_wage_monthly_approx"],
            "expected_real_wage_growth_pct": row["real_wage_growth_pct"],
            "expected_macro_pressure": macro_pressure,
            "user_pressure_score": score,
            "predicted_user_repayment_burden": final_burden,
            "user_burden_numeric": PRESSURE_TO_NUM[final_burden],
            "reason_keys": reason_keys,
        })

    simulation = pd.DataFrame(rows)

    burden_distribution = simulation["predicted_user_repayment_burden"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
    burden_distribution.columns = ["burden_level", "months_count"]
    burden_distribution["share_pct"] = (burden_distribution["months_count"] / len(simulation) * 100).round(2)

    high_months = int((simulation["predicted_user_repayment_burden"] == "High").sum())
    medium_months = int((simulation["predicted_user_repayment_burden"] == "Medium").sum())
    low_months = int((simulation["predicted_user_repayment_burden"] == "Low").sum())
    high_share = high_months / len(simulation) if len(simulation) else 0
    medium_share = medium_months / len(simulation) if len(simulation) else 0

    min_cash_flow = float(simulation["monthly_cash_flow_after_payment"].min())
    min_balance = float(simulation["projected_balance_after_payment"].min())

    if high_share >= 0.30 or min_cash_flow < 0 or min_balance < 0:
        long_term_result = "High"
    elif high_months > 0 or medium_share >= 0.50:
        long_term_result = "Medium"
    else:
        long_term_result = "Low"

    long_term_summary = pd.DataFrame({
        "metric": [
            "loan_amount",
            "loan_term_months",
            "annual_interest_rate_pct",
            "monthly_payment",
            "initial_user_income",
            "final_projected_user_income",
            "initial_essential_expenses",
            "final_projected_essential_expenses",
            "low_burden_months",
            "medium_burden_months",
            "high_burden_months",
            "average_payment_to_income_pct",
            "maximum_total_debt_burden_pct",
            "minimum_monthly_cash_flow_after_payment",
            "minimum_projected_balance_after_payment",
            "long_term_result",
        ],
        "value": [
            user.loan_amount,
            user.loan_term_months,
            user.annual_interest_rate_pct,
            round(monthly_payment, 2),
            user.monthly_income,
            round(float(simulation["projected_user_income"].iloc[-1]), 2),
            user.essential_expenses,
            round(float(simulation["projected_essential_expenses"].iloc[-1]), 2),
            low_months,
            medium_months,
            high_months,
            round(float(simulation["payment_to_income_pct"].mean()), 2),
            round(float(simulation["total_debt_burden_pct"].max()), 2),
            round(min_cash_flow, 2),
            round(min_balance, 2),
            long_term_result,
        ],
    })

    return simulation, burden_distribution, long_term_summary

# ============================================================
# RESULT HELPERS
# ============================================================

def get_summary_value(summary: pd.DataFrame, metric: str):
    result = summary.loc[summary["metric"] == metric, "value"]
    if result.empty:
        return None
    return result.iloc[0]


def generate_recommendation(level: str) -> tuple[str, str, str]:
    if level == "High":
        return t("result_high_title"), "danger-box", t("result_high_body")
    if level == "Medium":
        return t("result_medium_title"), "warning-box", t("result_medium_body")
    return t("result_low_title"), "green-box", t("result_low_body")

# ============================================================
# UI
# ============================================================

st.markdown(
    f"""
<div class="hero">
  <h1>💳 {t('hero_title')}</h1>
  <p>{t('hero_subtitle')}</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="info-box">
<b>{t('intro_title')}</b><br>
{t('intro_text')}
</div>
""",
    unsafe_allow_html=True,
)

try:
    macro_df = load_macro_dataset()
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.success(t("loaded_ok"))
    st.caption(f"{t('loaded_period')}: {macro_df['date'].min().date()} — {macro_df['date'].max().date()}")
    st.caption(f"{t('loaded_rows')}: {len(macro_df)}")
    st.markdown("---")
    st.caption(t("disclaimer_short"))

st.markdown(f"### {t('loan_details')}")

col1, col2, col3 = st.columns(3)
with col1:
    loan_amount = st.number_input(t("loan_amount"), min_value=0.0, value=50_000_000.0, step=500_000.0, format="%.0f")
with col2:
    annual_interest_rate_pct = st.number_input(t("annual_interest"), min_value=0.0, max_value=100.0, value=28.0, step=0.5)
with col3:
    term_options = [1, 2, 3, 5, 7, 10, 15, 20]
    loan_term_years = st.selectbox(t("loan_term"), term_options, index=3, format_func=lambda x: f"{x} {'year' if LANG == 'en' and x == 1 else 'years' if LANG == 'en' else 'лет' if LANG == 'ru' else 'yil'}")

loan_term_months = int(loan_term_years * 12)

col4, col5 = st.columns(2)
with col4:
    loan_start_date = st.date_input(t("loan_start"), value=date(2026, 1, 1))
with col5:
    st.metric(t("term_months"), f"{loan_term_months}")

st.markdown(f"### {t('financial_situation')}")

col6, col7, col8 = st.columns(3)
with col6:
    monthly_income = st.number_input(t("monthly_income"), min_value=0.0, value=5_000_000.0, step=100_000.0, format="%.0f")
with col7:
    essential_expenses = st.number_input(t("essential_expenses"), min_value=0.0, value=2_000_000.0, step=100_000.0, format="%.0f")
with col8:
    existing_loan_payments = st.number_input(t("existing_payments"), min_value=0.0, value=500_000.0, step=50_000.0, format="%.0f")

col9, col10, col11 = st.columns(3)
with col9:
    current_balance = st.number_input(t("current_balance"), min_value=0.0, value=800_000.0, step=50_000.0, format="%.0f")
with col10:
    salary_day = st.slider(t("salary_day"), 1, 31, 15)
with col11:
    payment_due_day = st.slider(t("payment_day"), 1, 31, 10)

st.markdown(f"### {t('future_assumptions')}")

salary_modes = [t("salary_follow_avg"), t("salary_fixed"), t("salary_none")]
col12, col13, col14 = st.columns(3)
with col12:
    salary_growth_mode = st.selectbox(t("salary_projection"), salary_modes, index=0)
with col13:
    expected_annual_salary_growth_pct = st.number_input(
        t("salary_growth"),
        min_value=-20.0,
        max_value=100.0,
        value=8.0,
        step=0.5,
        disabled=salary_growth_mode != t("salary_fixed"),
    )
with col14:
    expenses_grow_with_inflation = st.toggle(t("expenses_inflation"), value=True)

st.markdown(
    f"""
<div class="info-box">
<b>{t('context_auto_title')}</b><br>
{t('context_auto_text')}
</div>
""",
    unsafe_allow_html=True,
)

run = st.button(t("run_button"), type="primary", use_container_width=True)

if not run:
    st.markdown(f"<div class='disclaimer'><b>{t('disclaimer_short')}</b></div>", unsafe_allow_html=True)
    st.stop()

if monthly_income <= 0:
    st.error(t("income_error"))
    st.stop()

user = UserInput(
    loan_amount=loan_amount,
    annual_interest_rate_pct=annual_interest_rate_pct,
    loan_term_months=loan_term_months,
    monthly_income=monthly_income,
    essential_expenses=essential_expenses,
    existing_loan_payments=existing_loan_payments,
    current_balance=current_balance,
    salary_day=salary_day,
    payment_due_day=payment_due_day,
    loan_start_date=pd.to_datetime(loan_start_date).to_period("M").to_timestamp(),
    salary_growth_mode=salary_growth_mode,
    expected_annual_salary_growth_pct=expected_annual_salary_growth_pct,
    expenses_grow_with_inflation=expenses_grow_with_inflation,
)

macro_forecast = build_macro_forecast(macro_df, user.loan_start_date, user.loan_term_months)
if len(macro_forecast) < user.loan_term_months:
    st.error("The forecast could not be generated for the full loan term.")
    st.stop()

loan_simulation, burden_distribution, long_term_summary = simulate_user_loan_burden(user, macro_forecast)
long_term_level = str(get_summary_value(long_term_summary, "long_term_result"))
rec_title, rec_css, rec_body = generate_recommendation(long_term_level)

st.markdown("---")
st.markdown(f"## {t('result_title')}")

st.markdown(
    f"""
<div class="{rec_css}">
<h3 style="margin-top:0;">{rec_title}</h3>
<p style="margin-bottom:0;">{rec_body}</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(f"### {t('key_numbers')}")

monthly_payment = float(get_summary_value(long_term_summary, "monthly_payment") or 0)
high_months = int(get_summary_value(long_term_summary, "high_burden_months") or 0)
medium_months = int(get_summary_value(long_term_summary, "medium_burden_months") or 0)
low_months = int(get_summary_value(long_term_summary, "low_burden_months") or 0)
avg_pti = float(get_summary_value(long_term_summary, "average_payment_to_income_pct") or 0)
max_debt = float(get_summary_value(long_term_summary, "maximum_total_debt_burden_pct") or 0)
min_cash = float(get_summary_value(long_term_summary, "minimum_monthly_cash_flow_after_payment") or 0)

m1, m2, m3, m4 = st.columns(4)
with m1:
    simple_metric(t("monthly_payment"), fmt_uzs(monthly_payment))
with m2:
    simple_metric(t("avg_pti"), fmt_pct(avg_pti))
with m3:
    simple_metric(t("max_debt"), fmt_pct(max_debt))
with m4:
    simple_metric(t("min_cash"), fmt_uzs(min_cash))

st.markdown(f"### {t('burden_distribution')}")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(pressure_badge("Low"), unsafe_allow_html=True)
    st.metric(t("low_months"), low_months)
with c2:
    st.markdown(pressure_badge("Medium"), unsafe_allow_html=True)
    st.metric(t("medium_months"), medium_months)
with c3:
    st.markdown(pressure_badge("High"), unsafe_allow_html=True)
    st.metric(t("high_months"), high_months)

burden_chart = burden_distribution.copy()
burden_chart["burden_level"] = burden_chart["burden_level"].map(lambda x: pressure_display(x))
st.bar_chart(burden_chart.set_index("burden_level")[["months_count"]], height=260)

st.markdown(f"### {t('forecast_title')}")
chart_df = loan_simulation[["date", "payment_to_income_pct", "total_debt_burden_pct"]].copy()
chart_df = chart_df.rename(columns={
    "payment_to_income_pct": t("chart_pti"),
    "total_debt_burden_pct": t("chart_debt"),
}).set_index("date")
st.line_chart(chart_df, height=320)
st.caption(t("forecast_caption"))

st.markdown(f"### {t('economic_context')}")
econ_chart = macro_forecast[["date", "inflation_yoy_pct", "policy_rate_pct", "real_wage_growth_pct"]].copy()
econ_chart = econ_chart.rename(columns={
    "inflation_yoy_pct": t("chart_inflation"),
    "policy_rate_pct": t("chart_rate"),
    "real_wage_growth_pct": t("chart_wage"),
}).set_index("date")
st.line_chart(econ_chart, height=300)
st.markdown(f"<div class='small-muted'>{t('economic_context_note')}</div>", unsafe_allow_html=True)

st.markdown(f"### {t('why_result')}")
important_rows = loan_simulation.sort_values(["user_pressure_score", "loan_month"], ascending=[False, True]).head(8)
unique_reason_keys: list[str] = []
for keys in important_rows["reason_keys"].tolist():
    for key in keys:
        if key not in unique_reason_keys:
            unique_reason_keys.append(key)

if unique_reason_keys:
    for key in unique_reason_keys[:7]:
        st.write(f"- {t(key)}.")
else:
    st.write(f"- {t('improve_monitor')}")

st.markdown(f"### {t('improve_result')}")
improvements = []
if payment_due_day < salary_day:
    improvements.append(t("improve_payment_date"))
if avg_pti >= 25:
    improvements.append(t("improve_reduce_amount"))
if max_debt >= 35:
    improvements.append(t("improve_avoid_debt"))
if min_cash < 0:
    improvements.append(t("improve_buffer"))
if monthly_income > 0 and essential_expenses / monthly_income > 0.45:
    improvements.append(t("improve_expenses"))
if not improvements:
    improvements.append(t("improve_monitor"))

for item in improvements:
    st.write(f"- {item}")

st.markdown(f"### {t('monthly_table')}")
show_cols = [
    "date", "loan_month", "monthly_payment", "projected_user_income", "projected_essential_expenses",
    "payment_to_income_pct", "total_debt_burden_pct", "monthly_cash_flow_after_payment",
    "projected_balance_after_payment", "expected_inflation_yoy_pct", "expected_refinancing_rate_pct",
    "expected_average_salary", "predicted_user_repayment_burden",
]

table_df = loan_simulation[show_cols].copy()
table_df["predicted_user_repayment_burden"] = table_df["predicted_user_repayment_burden"].map(lambda x: pressure_display(x))
table_df = table_df.rename(columns={
    "date": t("col_date"),
    "loan_month": t("col_month"),
    "monthly_payment": t("col_payment"),
    "projected_user_income": t("col_income"),
    "projected_essential_expenses": t("col_expenses"),
    "payment_to_income_pct": t("col_pti"),
    "total_debt_burden_pct": t("col_debt"),
    "monthly_cash_flow_after_payment": t("col_cash"),
    "projected_balance_after_payment": t("col_balance"),
    "expected_inflation_yoy_pct": t("col_inflation"),
    "expected_refinancing_rate_pct": t("col_rate"),
    "expected_average_salary": t("col_avg_salary"),
    "predicted_user_repayment_burden": t("col_burden"),
})

st.dataframe(
    table_df.style.format({
        t("col_payment"): "{:,.0f}",
        t("col_income"): "{:,.0f}",
        t("col_expenses"): "{:,.0f}",
        t("col_pti"): "{:.1f}",
        t("col_debt"): "{:.1f}",
        t("col_cash"): "{:,.0f}",
        t("col_balance"): "{:,.0f}",
        t("col_inflation"): "{:.1f}",
        t("col_rate"): "{:.1f}",
        t("col_avg_salary"): "{:,.0f}",
    }),
    use_container_width=True,
    hide_index=True,
)

csv = loan_simulation.to_csv(index=False).encode("utf-8")
st.download_button(
    t("download_csv"),
    data=csv,
    file_name="loan_burden_simulation.csv",
    mime="text/csv",
)

st.markdown(f"<div class='disclaimer'><b>{t('research_disclaimer')}</b></div>", unsafe_allow_html=True)
