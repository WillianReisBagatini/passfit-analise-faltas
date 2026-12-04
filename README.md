# PassFit — O que está relacionado às faltas nas aulas reservadas

Análise de dados para entender **por que alunos reservam aulas pelo app PassFit e não comparecem**, e o que a plataforma pode fazer para reduzir essas faltas.

> Projeto de estudo de caso. O PassFit é um app fictício (inspirado em plataformas como o Gympass) que reúne academias parceiras.

---

## A pergunta

Academias parceiras reclamaram que alunos reservam vaga e não aparecem, deixando lugares vazios. A partir disso, a análise responde:

**Quais características da reserva estão relacionadas a uma maior chance de falta, e o que o PassFit pode fazer para reduzi-la?**

| | |
|---|---|
| **Métrica** | Taxa de faltas = reservas sem comparecimento ÷ total de reservas |
| **Período** | Março a maio de 2026 |
| **Base** | 900 reservas, 4 academias parceiras |

## Principais resultados

Taxa média de faltas: **10,6%**.

| Hipótese | O que testamos | Resultado | Relação média com a chance de falta |
|---|---|---|---|
| H1 | Lembrete enviado está relacionado a menos faltas | ✅ Confirmada | **−7,4 p.p.** |
| H2 | Mais antecedência está relacionada a mais faltas | ✅ Confirmada | **+2,0 p.p. por dia** (+15,0 p.p. para 7 dias vs. no dia) |
| H2b | O lembrete reduz a relação entre antecedência e falta | ✅ Confirmada | +2,7 p.p./dia sem lembrete vs. +1,5 p.p./dia com lembrete |
| H3 | Assinantes corporativos faltam mais | ⚠️ Indício (só a 10%) | +3,7 p.p. |
| H4 | Horário e dia da semana estão relacionados à falta | ❌ Não confirmada | Testes conjuntos sem significância |

Academia, modalidade e mês também **não** mostram relação consistente com as faltas: o padrão se repete em toda a plataforma.

![Taxa de faltas por antecedência, com e sem lembrete](resultados/grafico2_antecedencia_x_lembrete.png)

Reservas feitas com **7 dias ou mais e sem lembrete** têm **56% de faltas**. Mesmo com lembrete, essa faixa fica em 23%, mais que o dobro da média.

![Efeitos marginais médios do modelo](resultados/grafico1_efeitos_marginais.png)

## Recomendações

1. **Confirmação de presença 24h antes** para reservas feitas com 3 dias ou mais, liberando a vaga se o aluno não confirmar.
2. **Lembrete em 100% das reservas**, validado com um teste A/B (hoje, cerca de 60% das reservas recebem lembrete).
3. **Piloto com empresas clientes**: relatório mensal de reservas e faltas para o RH.

## Metodologia

1. **Preparação:** padronização de textos e acentos, conversão de Sim/Não para 0/1, tratamento de antecedência não registrada (variável indicadora própria) e extração do mês.
2. **Análise descritiva:** taxa de faltas geral e por segmento.
3. **Modelo probit** da probabilidade de falta, com erros-padrão robustos. Variáveis: lembrete, antecedência, interação lembrete × antecedência, tipo de assinatura, horário e dia da semana, com controles de modalidade, academia e mês.
4. **Efeitos marginais médios (AME):** traduzem o modelo em pontos percentuais de probabilidade. Calculados por cenários contrafactuais, com erros-padrão pelo método delta.
5. **Testes de Wald conjuntos** para horário, dia, modalidade, academia e mês.
6. **Robustez:** os mesmos efeitos estimados por logit e por MQO (modelo de probabilidade linear). Todos os sinais se mantêm nos três modelos.
7. **Nível de significância:** 10% (intervalos de confiança de 90%), configurável no topo do script.

Ajuste do modelo: pseudo-R² de McFadden de 0,30 e AUC de 0,86.

## Limitações

- **Relação, não causa.** Os dados são observacionais: mostram o que acontece junto com a falta, não o que a provoca. O lembrete, por exemplo, não foi enviado ao acaso. Só um teste A/B confirmaria seu efeito.
- **Probabilidade média.** Os efeitos são médias sobre todas as reservas. Para um aluno específico, a relação pode ser maior ou menor.
- **Base relativamente pequena.** São 900 reservas em 3 meses, e alguns grupos têm poucas observações. O resultado dos corporativos é um indício, não uma conclusão firme.
- **Informações ausentes.** Não há histórico do aluno, motivo da falta nem distância até a academia.

## Como rodar

```bash
pip install -r requirements.txt
python analise_faltas_passfit.py "dados/sua_base.csv"
```

Também aceita `.xlsx` e `.ods` (aba padrão: `2026_12_04_passfit_reservas`, alterável com `--aba`). Sem argumento, o script pede o caminho do arquivo.

O script não depende de `statsmodels`: o probit, o logit e os efeitos marginais são estimados diretamente por máxima verossimilhança com `numpy` e `scipy`.

### O que é gerado (pasta `resultados_passfit/`)

| Arquivo | Conteúdo |
|---|---|
| `grafico1_efeitos_marginais.png` | Efeito de cada fator, com intervalo de confiança |
| `grafico2_antecedencia_x_lembrete.png` | Taxa de faltas por antecedência, com e sem lembrete |
| `resultados_passfit.xlsx` | Resumo das hipóteses, taxas por segmento, efeitos marginais, coeficientes, testes de Wald, ajuste e robustez |
| `resumo_analise.txt` | Resumo em texto |

## Estrutura do repositório

```
├── analise_faltas_passfit.py   # análise completa
├── requirements.txt
├── dados/                      # coloque a base aqui (não versionada)
└── resultados/                 # gráficos e resumo da execução de referência
```

## Autor

Willian Reis Bagatini · Ciências Econômicas (UFSC)
