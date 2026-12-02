# Linguagem para modelos de Machine Learning

Esta linguagem descreve três tipos de bloco: `Dataset` (dados), `Model`
(modelo) e `Experiment` (experimento). A gramática atual é a
versão 3, que também aceita listas de valores padrão, e está em
[`GLC/language_v3.lark`](./GLC/language_v3.lark) (com cópia idêntica em
[`Compilador/grammar.lark`](./Compilador/grammar.lark)); as versões 1 e 2 não
estão no repositório. O esboço original é preservado em
[`GLC/lang.txt`](./GLC/lang.txt); ele ilustra a ideia inicial, mas ainda contém corpos
algorítmicos e não segue a gramática declarativa atual. Os exemplos são
[`GLC/exemplo_pollutn.lang`](./GLC/exemplo_pollutn.lang) (série temporal),
[`GLC/exemplo_perceptron.lang`](./GLC/exemplo_perceptron.lang) (perceptron) e
[`GLC/exemplo_elm_regressao.lang`](./GLC/exemplo_elm_regressao.lang) (ELM para
regressão).

## Blocos e funções de interface

Todo bloco é delimitado por `{` e `}` e contém somente declarações de
funções de interface. Para corresponder ao exemplo atual, cada bloco tem um
tipo, um nome após `:`, ao menos uma função; cada função tem parâmetros,
retorno e termina com `;`:

```text
method nome(Tipo parametro, Tipo opcional = valor) -> TipoDeRetorno;
```

Uma declaração não tem corpo: não pode conter atribuições, chamadas, laços,
condicionais ou código algorítmico. Exemplos de cabeçalhos são
`Dataset TimeSeries: pollution`, `Model LinearRegression: linear` e
`Experiment ValidationSearch: pollution_forecast`.

### Dados (`Dataset`)

O bloco de dados declara interfaces para:

- indicar a origem, como um arquivo;
- definir as proporções de treino, validação e teste;
- declarar pré-processamentos e em qual partição ajustá-los;
- caracterizar os dados (por exemplo, série temporal ou dados tabulares).

Exemplo:

```text
Dataset TimeSeries: pollution {
    method source(String path = "pollutn.txt") -> TimeSeries;
    method split(Real train = 0.6, Real validation = 0.2, Real test = 0.2) -> Partitions;
    method normalize_min_max(Partition fit_on = train) -> TimeSeries;
}
```

### Modelos (`Model`)

Um modelo declara as interfaces `train` e `predict`. Seus parâmetros e tipos
de retorno descrevem o contrato; o bloco não contém a implementação do
algoritmo.

```text
Model LinearRegression: linear {
    method train(Train X, Target Y) -> LinearRegression;
    method predict(Dataset X) -> Prediction;
}
```

### Experimentos (`Experiment`)

O experimento declara a interface de alto nível que configura e executa o
fluxo de avaliação. A busca por hiperparâmetros, a seleção do melhor modelo e
a avaliação final são responsabilidades do compilador, não um corpo escrito
na linguagem.

```text
Experiment ValidationSearch: pollution_experiment {
    method run(
        TimeSeries data = pollution,
        LinearRegression model = linear,
        Integer dimension = 30,
        Integer step_ahead = 1,
        Metric validation_metric = MSE
    ) -> TestEvaluation;
}
```

## Exemplo: previsão da série de poluição

[`GLC/exemplo_pollutn.lang`](./GLC/exemplo_pollutn.lang) declara as mesmas etapas
computacionais principais de [`GLC/codigo_pollutn.py`](./GLC/codigo_pollutn.py), sem
plotagem nem autocorrelação:

1. carregar `pollutn.txt`;
2. separar 60% para treino, 20% para validação e o restante para teste;
3. ajustar a normalização min-max usando o treino e aplicá-la ao conjunto;
4. gerar janelas de defasagens variando a dimensão de 1 a 30;
5. treinar regressão linear por pseudoinversa;
6. selecionar a dimensão de menor MSE de validação e avaliar o modelo
   selecionado no teste.

Para gerar código equivalente, o compilador precisa associar as interfaces
declaradas a regras de geração. Neste exemplo, `run` representa o fluxo
completo acima, `train`/`predict` representam a regressão linear e as funções
do `Dataset` representam carregamento, divisão, normalização e criação das
janelas. A gramática define apenas a forma sintática dessas declarações; este
repositório ainda não implementa a tradução para Python.

## Exemplo: perceptron para XOR

[`GLC/exemplo_perceptron.lang`](./GLC/exemplo_perceptron.lang) declara uma fonte
tabular com a tabela-verdade XOR (`X = [[0,0], [0,1], [1,0], [1,1]]` e
`Y = [0,1,1,0]`) e um `KernelPerceptron`. A assinatura de `train` mantém os
parâmetros configuráveis de [`GLC/codigo_pereptron.py`](./GLC/codigo_pereptron.py): limiar `0.6`,
taxa de aprendizado `0.01`, deslocamento do kernel `1`, grau do kernel `2` e
inicialização aleatória dos pesos. O experimento recebe o próprio `Dataset`
como `Tabular features = xor` e o modelo como `KernelPerceptron model =
xor_perceptron`; não há parâmetro separado para os rótulos, porque o bloco
`xor` já declara `targets`. Os nomes `"xor_truth_table"` e `"xor_labels"`
aparecem apenas como strings dentro do `Dataset`, não como blocos que possam
ser referenciados. O experimento declara a execução do
treinamento; não descreve a transformação do kernel, as atualizações dos
pesos, a condição de parada ou a plotagem, que são responsabilidade do código
gerado/compilador.

Como no exemplo de série temporal, este arquivo descreve as interfaces e os
parâmetros, mas ainda não pode ser traduzido automaticamente: o compilador
precisa implementar a associação entre esses contratos e o Python de destino.

## Exemplo: Extreme Learning Machine para regressão

[`GLC/exemplo_elm_regressao.lang`](./GLC/exemplo_elm_regressao.lang) declara a origem
`CPU_Performance.xlsx`, a seleção das colunas, a divisão 60/20/20 e a
normalização min-max usada pelo código em
[`GLC/codigo_elm_regressao.py`](./GLC/codigo_elm_regressao.py). Apesar dos
imports comentados de `MLPRegressor`, o código executável usa Extreme Learning Machine
para regressão. O modelo expõe somente `train` e
`predict`. A lista de neurônios ocultos `[10, 20, 30, 40, 50]`, a sigmoide,
a inicialização aleatória uniforme e a semente `10` são parâmetros de
interface; a seleção pelo MSE de validação e a avaliação de teste ficam a
cargo do código gerado. A interface do experimento também declara a
restauração da escala original das previsões de teste usando os limites do
alvo calculados no treino.

O exemplo não descreve a pseudoinversa, a construção da camada oculta, a
normalização ou o treinamento como algoritmo. Essas operações pertencem ao
compilador/backend. Em particular, `python_random_seed = 10` reflete
`random.seed(10)` no arquivo Python; o código também usa `np.random.rand`
para inicializar pesos e bias sem semear o gerador NumPy.

## Sintaxe coberta pela gramática atual

Parâmetros usam `Tipo nome`; cada parâmetro pode receber como valor padrão
somente um identificador, um número (inclusive com sinal), uma string entre
aspas duplas ou uma lista desses valores. A gramática não inclui expressões
nem operadores — aritméticos, matriciais, lógicos ou de comparação — porque
eles não são necessários para descrever as interfaces dos exemplos. Também
não inclui chamadas, indexação ou fatias. Comentários de linha começam com
`//`.

A gramática da versão 3 aceita os três exemplos acima e permanece
intencionalmente mínima: só reconhece blocos nomeados e assinaturas com
parâmetros, valores padrão simples ou listas e tipo de retorno. Ela valida a
sintaxe, mas não gera Python. Para ampliar a linguagem, atualize a gramática e
esta documentação em conjunto. Restrições semânticas, como validar que as
proporções de split somam 1, ficam a cargo do
[analisador semântico](#analisador-semântico).

## Um compilador para os três exemplos

Um único compilador pode atender aos exemplos usando um parser comum e regras
de geração específicas para cada fluxo: regressão linear em
[`GLC/exemplo_pollutn.lang`](./GLC/exemplo_pollutn.lang), perceptron com kernel em
[`GLC/exemplo_perceptron.lang`](./GLC/exemplo_perceptron.lang) e ELM para regressão em
[`GLC/exemplo_elm_regressao.lang`](./GLC/exemplo_elm_regressao.lang). A
[`GLC/language_v3.lark`](./GLC/language_v3.lark) reconhece a sintaxe dos três; porém,
ela não gera Python, e o compilador ainda não está implementado.

Para gerar código equivalente, será necessário definir e implementar o
significado das interfaces e associá-las aos algoritmos de cada modelo.
Também há detalhes que as declarações atuais não especificam por completo:
por exemplo, os valores da tabela XOR estão em comentários e em strings
(`"xor_truth_table"`, `"xor_labels"`), não como dados interpretados pela
gramática. O compilador precisará conhecer essa fonte ou recebê-la
explicitamente. Portanto, a arquitetura comum é viável, mas a gramática e os
exemplos, isoladamente, ainda não bastam para gerar os três programas.

## Analisador semântico

[`Compilador/semantic.py`](./Compilador/semantic.py) é a etapa entre o parser
e o interpretador. Ele recebe o `Program` de
[`Compilador/ast.py`](./Compilador/ast.py), monta a tabela de símbolos e
verifica as regras abaixo. Não gera nem executa código. **Erros** impedem a
execução; **avisos** não.

```bash
# analisar um arquivo (código de saída 1 se houver erros)
python -m Compilador.semantic GLC/exemplo_pollutn.lang
python -m Compilador.semantic GLC/exemplo_pollutn.lang --json

# testes
python -m unittest discover -s Compilador/tests -t .
```

```python
from Compilador.semantic import analyze, analyze_source

result = analyze(program)        # Program vindo de parser.parse_source
result = analyze_source(texto)   # parse + análise
result.raise_if_errors()         # levanta SemanticError se houver erros
```

### Códigos

| Código | Tipo | Regra |
|---|---|---|
| E101 | erro | nome de instância duplicado |
| E102 | erro | método duplicado no mesmo bloco |
| E103 | erro | parâmetro duplicado no mesmo método |
| E201 | erro | `Model` sem `train` ou `predict` |
| E202 | erro | `Experiment` sem `run` |
| E301 | erro | o tipo do parâmetro é o de um bloco declarado, mas o identificador não é um bloco declarado |
| E302 | erro | o identificador aponta para um bloco de tipo diferente do tipo do parâmetro |
| E401 | erro | valor incompatível com o tipo: `Integer` só inteiro; `Real` inteiro ou decimal; `String` só string; `IntegerList` lista de inteiros |
| E402 | erro | valor fora do tipo enumerado (ex.: `Metric`, `Partition`) |
| E501 | erro | proporção de `split` fora de [0, 1] ou soma diferente de 1 (tolerância `1e-9`) |
| E502 | erro | `hidden_neurons`, `max_dimension` ou `step_ahead` ≤ 0 |
| W601 | aviso | identificador com tipo desconhecido: não é possível verificar |
| W602 | aviso | `split` com proporção sem valor padrão: a soma não pode ser verificada |
| W603 | aviso | `Dataset` ou `Model` não referenciado por nenhum `Experiment` |
| W604 | aviso | `IntegerList` vazia |
| W605 | aviso | intercepto `zeros` em `add_intercept` (reproduz o código original de poluição, que parece ter um bug) |

Os valores válidos dos tipos enumerados, os métodos obrigatórios e os
parâmetros que devem ser positivos ficam em dicionários no topo de
`semantic.py` (`ENUM_TYPES`, `REQUIRED_METHODS`, `POSITIVE_PARAMS`).

### Formato do resultado

`analyze` devolve um `SemanticResult` (dataclasses; `to_dict()` e `to_json()`
geram JSON):

```text
SemanticResult
  ok        bool: True se não houver erros
  errors    [Diagnostic]
  warnings  [Diagnostic]
  symbols   SymbolTable { blocks: {nome: BlockSymbol} }
  program   o Program recebido, intacto (fora do JSON)

Diagnostic   { code, severity, message, line, col, location }
             location ex.: "pollution_forecast.run(step_ahead)"
BlockSymbol  { category, type, name, methods: {nome: MethodSymbol}, line, col }
MethodSymbol { name, return_type, params: [ParamSymbol], line, col }
ParamSymbol  { type, name, default: ResolvedValue | null, line, col }
ResolvedValue{ kind, value, raw, ref, line, col }
  kind: int | real | string | int_list | list | enum | ref | ident | invalid
  value: já convertido (ex.: "0.6" -> 0.6, "[10, 20]" -> [10, 20])
  ref:  {category, type, name} do bloco, quando kind = "ref"
```

Exemplo: em `exemplo_pollutn.lang`, o parâmetro `data` de `run` vira
`{"kind": "ref", "value": "pollution", "ref": {"category": "Dataset",
"type": "TimeSeries", "name": "pollution"}}`.
