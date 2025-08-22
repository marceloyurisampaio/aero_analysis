from processador_etl import main as processar_dados
from analisador_dados_aerodinamicos import main as analisar_dados

if __name__ == '__main__':
    # Executa o processo limpeza e transformação dos dados
    print("Iniciando o processo ETL...")
    
    pasta_brutos = 'dados_aerodinamicos_brutos'
    pasta_processados = 'dados_aerodinamicos_limpos'
    
    processar_dados()
    
    # Executa a análise dos dados aerodinâmicos e plota os resultados para comparação
    analisar_dados()
