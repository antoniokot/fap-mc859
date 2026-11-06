# Relatório da Primeira Implementação

## Introdução

Essa primeira implementação foi feita em cima das instâncias disponíveis pelo modelo [Filadélfia](https://fap.zib.de/problems/Philadelphia/)

## Comparação entre Coloração Clássica e MS-FAP

- V = células (vértices);
- Existe aresta (u,v) ∈ E sempre que delta_matrix[u,v] > 0 (há conflito de interferência);
- O peso w(u,v) = delta_matrix[u,v] é a separação mínima exigida entre as frequências de u e v

| Coloração Clássica | MS-FAP |
| :--- | :---: |
|  1 cor por vértice  | m(v) frequências por célula (multicoloração) |
| Vértices adjacentes devem ter cores diferentes | Vértices adjacentes -> abs(f - g) >= d_uv (T-Coloring) |
| Minimizar o número de cores | Minimizar z_max = maior frequência usada |

## Resultados obtidos

> https://docs.google.com/spreadsheets/d/1neWgwrWJlCxnXdPmBijSV10KhglU7nBhi6bKbeCsbl4/edit?gid=0#gid=0

## Problemas encontrados e propostas de melhoria

### Desafios:

1) Entendimento dos conceitos iniciais do artigo: estrututura hexagonal, distâncias de reuso e conjuntos proibidos, etc.
2) Adaptação do problema para a programação: grade hexagonal, por exemplo;
3) Solução muito lenta e, consequentemente, lower bounds e upper bounds muito distantes dos relatados
na bibliografia disponível -> matriz de distâncias não correspondia com as dos problemas exibidos pelo Filadélfia;
4) Tratamento dos intervalos de distância de reuso;

### Propostas de melhoria:

1) Refazer as formulações do problema;
2) Diminuir a frequência máxima estimada;
3) Aperfeiçoar os intervalos de distância de reuso;
