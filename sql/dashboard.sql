-- Una consulta por gráfico. Si cambias catálogo o esquema, ajusta los nombres.

-- 1. Ventas reales frente a previsión (líneas, por fecha)
SELECT date, sum(sales) AS ventas_reales, round(sum(predicted_sales), 1) AS prevision
FROM workspace.m5_forecast.gold_inventory_recommendations
GROUP BY date ORDER BY date;

-- 2. Coste simulado por política de stock (barras)
SELECT policy, round(total_cost, 2) AS coste, round(fill_rate * 100, 1) AS demanda_cubierta_pct
FROM workspace.m5_forecast.gold_policy_costs ORDER BY coste;

-- 3. Comparación de modelos (tabla)
SELECT model, round(valid_rmse, 4) AS rmse_valid, round(test_rmse, 4) AS rmse_test,
       round(test_mae, 4) AS mae_test, selected
FROM workspace.m5_forecast.gold_model_results ORDER BY valid_rmse;

-- 4. Productos con más unidades sin cubrir (tabla)
SELECT item_id, sum(greatest(sales - recommended_stock, 0)) AS unidades_sin_cubrir, sum(sales) AS ventas
FROM workspace.m5_forecast.gold_inventory_recommendations
GROUP BY item_id ORDER BY unidades_sin_cubrir DESC LIMIT 20;
