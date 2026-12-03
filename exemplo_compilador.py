from lark import Lark, Tree


gramatica = r"""
?exp : exp_a "==" exp_a -> eq
     | exp_a "!=" exp_a -> neq
     | exp_a

?exp_a: exp_a "+" fator -> soma
    | exp_a "-" fator -> subt
    | fator

?fator: fator "*" termo -> mult
      | fator "/" termo -> divi
      | termo

?termo: NUM -> const
      | "(" exp ")"
      | VAR -> var
      | "-" termo -> sinal

?com: "print" "(" exp ")" -> print
    | VAR "<-" exp -> atrb
    | "break" -> break
    | "begin" com* "end" -> bloco
    | "if" exp "then" com ("else" com)? -> if
    | "while" exp "do" com -> while

dec : "var" VAR+ ";"

prog : dec+ com+

NUM: /[0-9]+/
SPACE: /[ \t\n\r]+/
VAR: /[a-záóíúé]+/

%ignore SPACE
"""

parser = Lark(gramatica, start='prog')

# Memória global para armazenar as variáveis
memoria = {"x" : 5}

def avaliar(no):
    """
    Função principal que percorre a árvore sintática (AST)
    e executa as instruções usando match/case.
    """
    match no.data:

        # --- EXPRESSÕES ---
        case "const":
            # return no.valor
            # Retorna o número inteiro convertendo o Token para string primeiro
            return int(str(no.children[0]))

        case "var":
            nome = str(no.children[0])
            valor = memoria.get(nome)
            if valor is None:
                raise Exception(f"Variável '{nome}' não declarada")
            return valor
        case "eq":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            if esq==dir:
                return 1
            else:
                return 0
        case "sinal":
            dir = avaliar(no.children[0])
            return - dir
        case "neq":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            return 1 if esq!=dir else 0

        case "soma":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            return esq + dir
        case "subt":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            return esq - dir
        case "divi":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            return esq / dir

        case "mult":
            esq = avaliar(no.children[0])
            dir = avaliar(no.children[1])
            return esq * dir

        # --- COMANDOS ---
        case "break":
            return "broken"
        case "print":
            exp = no.children[0]
            valor = avaliar(exp)
            print(valor)
            return "normal"

        case "atrb":
            nome = str(no.children[0])
            exp = no.children[1]
            valor = avaliar(exp)
            memoria[nome] = valor
            return "normal"

        case "bloco":
            for comando in no.children:
                flag = avaliar(comando)
                if flag=="broken":
                    return "broken"
            return "normal"

        case "if":
            cond = no.children[0]
            c_true = no.children[1]
            # Verifica se o filho 2 (else) existe
            c_false = no.children[2] if len(no.children) > 2 else None

            valor = avaliar(cond)
            if valor != 0:
                return avaliar(c_true)
            elif c_false is not None:
                return avaliar(c_false)
            return "normal"

        case "while":
            cond = no.children[0]
            corpo = no.children[1]
            while avaliar(cond) != 0:
                flag = avaliar(corpo)
                if flag=="broken":
                   return "normal"
            return "normal"
        case "dec":
            for v in no.children:
                nome = str(v)
                memoria[nome] = 0
            return "normal"
        case "prog":
            for v in no.children:
                avaliar(v)
            return "normal"
        case _:
            # Caso caiamos em um nó que não foi mapeado
            raise Exception(f"Nó desconhecido na AST: {no.data}")


# ==========================================
# 3. TESTE DO CÓDIGO
# ==========================================
def teste():

    codigo_teste = """
    var x soma ;
    begin
        x <- 20
        soma <- 0
        if x == 10 then
           soma <- sona + 1
        while x != 0 do
        begin
            print(x)
            soma <- soma + x
            x <- x - 1
        end
        print(soma)
    end
    """
    memoria.clear()
    print("--- Código Fonte ---")
    print(codigo_teste)

    # Gerando a Árvore Sintática (AST)
    arvore = parser.parse(codigo_teste)
    print("--- Compilado e Executando --- ")
    # Executando o interpretador
    avaliar(arvore)
teste()


#Analisador Semantico programas

declaracoes = set ()

erros = [ ]
def analise(t:Tree):
   if isinstance(t,Token):
       return True

   match t.data:
      case "const":
          t.valor = int(str(t.children[0]))
          return True
      case "var":
          nome = str(t.children[0])
          if nome not in declaracoes:
               print(f"variável {nome} não declarada")
               return False
          return True
      case "atrb":
          nome = str(t.children[0])
          expr = analise(t.children[1])
          if nome not in declaracoes:
               print(f"variável {nome} não declarada")
               return False
          return expr
      case "dec":
          resultado = True
          for v in t.children:
              nome = str(v)
              resultado = True
              if nome in declaracoes:
                  print(f"variavel {nome} declarada várias vezes")
                  resultado = False
              declaracoes.add(nome)
          return resultado

      case _:
          n_erros = 0
          for ch in t.children:
              #print(f"verificando : {str(ch)}")
              if not analise(ch):
                   n_erros = n_erros + 1
          return n_erros==0


def interpretador(program:str):
     declaracoes.clear()
     memoria.clear()
     t = parser.parse(program)
     result = analise(t)
     if not result:
          print("Erros semanticos detectados: ")
          for e in erros:
              print(f"   {e}")
          return False
     print("Nenhum erro foi identificado. Iniciando a execução")
     avaliar(t)

interpretador("""
var soma temp i j;
begin
   soma <- 0
   i <- 0
   while i != 1000 do
   begin
      temp <- 0
      j <- 0
      while j != 1000 do
      begin
         j <- j + 1
         temp <- temp + i*j
      end
      soma <- soma + temp
      i <- i + 1
   end
   print(soma)
end

""")

