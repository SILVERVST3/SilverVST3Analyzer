# Silver VST3 Analyzer — Beta 2 (0.2.0-beta.2)

Versão experimental Windows x64, para testes com efeitos VST3 que você tem autorização para analisar. Não é recomendada para sessões críticas. Não altera arquivos do plugin de referência, nem requer contornar sua licença.

## Instalação portátil

1. Extraia todo o ZIP para uma pasta local gravável (por exemplo C:\Silver\Analyzer). Não execute de dentro do ZIP.
2. Mantenha o executável, SilverDatasetWorker.exe e a pasta Python juntos.
3. Para treinamento, instale Python 3.11 x64 (python.org) com o launcher Python. Execute Setup-Python.cmd uma vez; ele cria .venv e instala NumPy. Reabra o Analyzer. Se já possui Python com NumPy, informe o caminho do executável no campo Python.
4. Abra Silver VST3 Analyzer. Se necessário, instale o Microsoft Visual C++ Redistributable x64 oficial.

## Primeiro teste recomendado

- Abra um equalizador simples ou saturador mono/estéreo autorizado. Selecione 48 kHz e uma configuração moderada.
- Clique Build Dataset e selecione uma pasta gravável. O processo auxiliar gera Silver-capture/Silver-audio-dataset. Use Cancel Capture para interromper se necessário.
- Digite nome próprio (ex.: Silver Test EQ) e código exclusivo de quatro caracteres (ex.: St01).
- Clique Train + Export e selecione a pasta Silver-audio-dataset, não a pasta Silver-capture.
- Após conclusão, Open Output mostra models.json, fidelity.json, status.json, pipeline.log e Plugin. Inspecione as métricas antes de compilar.
- Envie o conteúdo de Plugin, incluindo .github, a um novo repositório GitHub, e acompanhe Actions. Baixe o artefato VST3 após compilação e teste em uma sessão de demonstração na frequência treinada.
- Envie os relatórios fidelity.json e pipeline.log, e o erro observado, para diagnóstico. Não compartilhe state.bin, dados pessoais ou arquivos proprietários.

## Limitações da beta

- A carga inicial do VST3 e as medições CSV continuam dentro do Analyzer; podem travar a interface. A captura de datasets é isolada, com timeout total (10/20/30 minutos para zero/um/dois controles), não watchdog por buffer.
- Apenas efeitos com um barramento de entrada e um de saída, mono/estéreo, são aceitos pela captura isolada. Sem sidechain, instrumentos ou multibarramentos. Alguns plugins não aceitam instâncias simultâneas ou modo offline.
- Capturas sintéticas curtas, até dois controles contínuos, parâmetros fixos durante cada clip. Sem treinamento GPU ou resampling.
- Projeto gerado usa Python apenas para treinamento/exportação. Em sample rate diferente do treinado o VST3 passa o áudio seco. Controles genéricos.
- Cancelamento pode deixar arquivos incompletos. O estado temporário do plugin é apagado após o worker encerrar normalmente ou por cancelamento; após falha abrupta do Analyzer, apague state.bin manualmente. Não publique a pasta de captura.
- Validação sintética e compilação não demonstram fidelidade com plugins reais. Nenhuma garantia de compatibilidade com todas as DAWs.

## Novidade Beta 2

Em Build Dataset, o treinamento compara o FIR de base, os modelos neurais existentes e cinco candidatos adaptativos (128/0, 256/0, 256/4, 256/8, 256/16: coeficientes/amostras de latência). O melhor modelo é escolhido pelo RMSE na validação. O VST3 informa ao host a latência adicional do modelo; a avaliação offline a compensa explicitamente. Não é necessário recapturar o dataset Beta 1. O relatório models.json contém adaptive_fir_trials e fidelity.json informa model_latency_samples. A seleção reutiliza a validação, não é teste independente. Os modelos condicionados permanecem inalterados.
