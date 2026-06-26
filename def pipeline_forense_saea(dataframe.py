def pipeline_forense_saea(dataframe_logs: pd.DataFrame) -> tuple:
    """
    Depura las trazas crudas de Moodle, ejecuta el algoritmo de sesionización 
    por inactividad física (theta = 15.0 min) y calibra empíricamente los 
    coeficientes beta mediante regularización logística L2 (Tíjonov).
    """
    # 1. Clasificación temporal e higiene digital de la huella transaccional
    dataframe_logs = dataframe_logs.sort_values(by=["student_hash", "timestamp"])
    dataframe_logs["timestamp"] = pd.to_datetime(dataframe_logs["timestamp"])
    dataframe_logs["delta_t"] = dataframe_logs.groupby("student_hash")["timestamp"].diff().dt.total_seconds() / 60.0
    
    # Parametrización del umbral crítico de fatiga digital o distracción (theta)
    theta = 15.0
    dataframe_logs["tiempo_efectivo"] = np.where(dataframe_logs["delta_t"] <= theta, dataframe_logs["delta_t"], 0.0)
    
    # 2. Ingeniería de características (Feature Engineering) agregada por indicador curricular
    df_features = dataframe_logs.groupby(["student_hash", "curriculum_indicator"]).agg(
        T_activo=("tiempo_efectivo", "sum"),
        E_brutos=("es_error", "sum"),
        Intentos=("es_intento", "sum"),
        P_longitudinal=("progreso_criterio", "max"),
        Mp_persistencia=("es_reintento_tras_error", "sum")
    ).reset_index()
    
    # Modelización relacional de la tasa de error (Er)
    df_features["Er"] = np.where(df_features["Intentos"] > 0, df_features["E_brutos"] / df_features["Intentos"], 0.0)
    
    # 3. Normalización Min-Max de los vectores de estado continuos para la Capa L2
    scaler = MinMaxScaler()
    df_features[["T_norm", "Er_norm", "P_norm", "Mp_norm"]] = scaler.fit_transform(
        df_features[["T_activo", "Er", "P_longitudinal", "Mp_persistencia"]]
    )
    
    # 4. Calibración algorítmica supervisada en la Capa L3 (Ajuste balanced SMOTE offline)
    X_train = df_features[["T_norm", "Er_norm", "Mp_norm"]]
    y_train = (df_features["Er_norm"] > 0.60) & (df_features["P_norm"] < 0.40)
    
    # Configuración del clasificador con penalización por máxima verosimilitud
    model_lr = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced', solver='lbfgs')
    model_lr.fit(X_train, y_train)
    
    # Extracción forense de los coeficientes reales optimizados en el experimento
    beta_0 = model_lr.intercept_[0]
    beta_1, beta_2, beta_3 = model_lr.coef_[0]
    
    return df_features, (beta_0, beta_1, beta_2, beta_3)
