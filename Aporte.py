import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

tempo_historico = '4mo'

carteira_config = {
    'ITSA3.SA': {'qtde': 82, 'meta': 10},
    'BBAS3.SA': {'qtde': 61, 'meta': 10},
    'EGIE3.SA': {'qtde': 27, 'meta': 10},
    'EQTL3.SA': {'qtde': 21, 'meta': 10},
    'SAPR3.SA': {'qtde': 110, 'meta': 10},
    'WEGE3.SA': {'qtde': 13, 'meta': 7},
    'RADL3.SA': {'qtde': 33, 'meta': 7},
    'B3SA3.SA': {'qtde': 61, 'meta': 7},
    'RENT3.SA': {'qtde': 15, 'meta': 7},
    'ABEV3.SA': {'qtde': 32, 'meta': 4},
    'ABCB4.SA': {'qtde': 21, 'meta': 4},
    'BPAC3.SA': {'qtde': 15, 'meta': 3},
    'FLRY3.SA': {'qtde': 18, 'meta': 3},
    'LEVE3.SA': {'qtde': 5,  'meta': 2},
    'CURY3.SA': {'qtde': 4,  'meta': 2},
    'VULC3.SA': {'qtde': 10,  'meta': 2},
    'SBSP3.SA': {'qtde': 1,  'meta': 2}, 
}

def gerar_analise_visual(df_rebalanceamento, tickers_carteira):
    print(f"\n⏳ Gerando gráficos de performance...")
    
    benchmarks = ['BOVA11.SA', 'IVVB11.SA']
    todos_tickers = tickers_carteira + benchmarks
    
    try:
        # Download com auto_adjust para evitar o aviso
        dados = yf.download(todos_tickers, period=tempo_historico, progress=False, auto_adjust=True)
        historico = dados['Close'].ffill()
        
        # Filtra apenas datas onde todos os ativos têm dados (evita NaN no início)
        historico = historico.dropna()
        
        if historico.empty:
            print("❌ Dados históricos insuficientes para gerar gráficos.")
            return

        # Cálculo do valor da carteira
        df_valor_diario = pd.DataFrame(index=historico.index)
        for ticker in tickers_carteira:
            if ticker in historico.columns:
                df_valor_diario[ticker] = historico[ticker] * carteira_config[ticker]['qtde']
        
        historico_carteira = df_valor_diario.sum(axis=1)
        
        # Comparativo Normalizado
        df_comp = pd.DataFrame({
            'Minha Carteira': historico_carteira,
            'BOVA11.SA': historico['BOVA11.SA'],
            'IVVB11.SA': historico['IVVB11.SA']
        })
        dados_norm = (df_comp / df_comp.iloc[0]) * 100

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Grafico 1: Performance
        ax1.plot(dados_norm.index, dados_norm['Minha Carteira'], label='Sua Carteira', linewidth=2, color='navy')
        ax1.plot(dados_norm.index, dados_norm['BOVA11.SA'], label='Ibovespa', linestyle='--', alpha=0.6)
        ax1.plot(dados_norm.index, dados_norm['IVVB11.SA'], label='S&P 500 (IVVB11)', linestyle='--', alpha=0.6)
        ax1.set_title(f"Performance Relativa")
        ax1.legend()
        ax1.grid(alpha=0.2)

        # Grafico 2: Alocação Atual
        df_pizza = df_rebalanceamento.sort_values(by='Valor_Atual', ascending=False)
        ax2.pie(df_pizza['Valor_Atual'], labels=df_pizza['Ativo'], autopct='%1.1f%%', startangle=90, colors=plt.cm.Paired.colors)
        ax2.add_artist(plt.Circle((0,0),0.70,fc='white'))
        ax2.set_title("Distribuição do Patrimônio")

        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"⚠️ Erro ao gerar visualização: {e}")

def calcular_aportes(aporte_financeiro):
    print(f"🔄 Obtendo cotações atualizadas...")
    tickers = list(carteira_config.keys())
    try:
        dados_recentes = yf.download(tickers, period="7d", progress=False, auto_adjust=True)['Close']
        if dados_recentes.empty:
            raise ValueError("Não foi possível obter preços do Yahoo Finance.")
        
        # Pega o último valor não nulo de cada coluna
        ultimo_preco = dados_recentes.ffill().iloc[-1]
    except Exception as e:
        print(f"❌ Erro crítico ao baixar preços: {e}")
        return

    lista_dados = []
    patrimonio_atual = 0

    for ticker, info in carteira_config.items():
        preco = ultimo_preco.get(ticker, np.nan)
        
        if np.isnan(preco):
            print(f"⚠️ Aviso: Pulando {ticker} devido a erro na cotação.")
            continue
            
        valor_posicao = preco * info['qtde']
        patrimonio_atual += valor_posicao
        
        lista_dados.append({
            'Ativo': ticker.replace('.SA', ''),
            'Ticker_Full': ticker,
            'Preco': preco,
            'Qtde_Atual': info['qtde'],
            'Valor_Atual': valor_posicao,
            'Meta_Pct': info['meta'] / 100
        })

    df = pd.DataFrame(lista_dados)
    patrimonio_futuro = patrimonio_atual + aporte_financeiro
    
    # Lógica de cálculo de compra
    df['Valor_Ideal'] = patrimonio_futuro * df['Meta_Pct']
    df['Falta_Comprar_R$'] = (df['Valor_Ideal'] - df['Valor_Atual']).clip(lower=0)
    
    total_gap = df['Falta_Comprar_R$'].sum()
    
    if total_gap > 0:
        # Distribui o aporte proporcionalmente ao que falta para cada meta
        df['Sugestao_R$'] = (df['Falta_Comprar_R$'] / total_gap) * aporte_financeiro
        df['Comprar_Qtde'] = np.floor(df['Sugestao_R$'] / df['Preco'])
        df['Gasto_Real'] = df['Comprar_Qtde'] * df['Preco']
    else:
        df['Comprar_Qtde'] = 0
        df['Gasto_Real'] = 0

    print("\n" + "="*60)
    print(f"💰 PATRIMÔNIO ATUAL: R$ {patrimonio_atual:,.2f}")
    print(f"💸 APORTE SOLICITADO: R$ {aporte_financeiro:,.2f}")
    print("="*60)

    df_compras = df[df['Comprar_Qtde'] > 0].sort_values(by='Gasto_Real', ascending=False)
    
    if df_compras.empty:
        print("✅ Sua carteira já está equilibrada.")
    else:
        print(f"{'ATIVO':<10} | {'QTD':<5} | {'PREÇO':<10} | {'TOTAL R$':<10}")
        print("-" * 60)
        for _, row in df_compras.iterrows():
            print(f"{row['Ativo']:<10} | {int(row['Comprar_Qtde']):<5} | {row['Preco']:>7.2f}    | {row['Gasto_Real']:>10.2f}")
        
        sobra = aporte_financeiro - df_compras['Gasto_Real'].sum()
        print("-" * 60)
        print(f"💵 Sobra no caixa: R$ {sobra:,.2f}")

    gerar_analise_visual(df, tickers)

if __name__ == "__main__":
    try:
        entrada = input("Digite o valor do aporte (ex: 1000): ").replace(',', '.')
        valor = float(entrada)
        calcular_aportes(valor)
    except Exception as e:
        print(f"❌ Erro na entrada: Certifique-se de digitar apenas números.")