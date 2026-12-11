# TraduMana (leitor-mtg)

TraduMana, "A magia fala a sua língua": app que lê pela câmera o nome de uma carta de Magic: The Gathering em inglês e mostra a versão oficial em português.

- `index.html`: teste de leitura com a câmera do celular (OCR do nome + busca no Scryfall).
- `prototipo/`: protótipo visual com câmera simulada.
- `prototipo/experiencia/`: protótipo clicável da experiência de uso (abas Ler, Partida, Decks, Preço e Coleção).
- `prototipo/marca/`: marca TraduMana (logo, slogan, cores) e três direções visuais para aprovar.

Conteúdo de fã, não oficial, não aprovado nem endossado pela Wizards of the Coast. Magic: The Gathering e os textos das cartas são propriedade da Wizards of the Coast LLC. Dados de cartas fornecidos pelo [Scryfall](https://scryfall.com).

## Instalar no Android (fora das lojas)

Baixe no celular: https://github.com/FeLeier/leitor-mtg/releases/latest/download/TraduMana.apk

1. Abra o link no navegador do celular Android e espere o download terminar.
2. Toque no arquivo baixado. Se aparecer o aviso de fonte desconhecida, toque em Configurações e ative "Permitir desta fonte" para o navegador, depois volte.
3. Toque em Instalar. Se o Play Protect avisar que o app é desconhecido, toque em "Mais detalhes" e "Instalar mesmo assim".
4. Abra o TraduMana, permita a câmera e espere baixar o banco de cartas (precisa de internet na primeira vez).

O APK abre o app publicado em feleier.github.io/leitor-mtg, então as melhorias do app chegam sozinhas. Só é preciso baixar um APK novo quando mudar algo em `app-android/` (ícone, permissões, versão do Android). A pasta `app-android/` também gera o pacote `.aab` para a Play Store (em Actions, artefato da compilação); para publicar na loja, troque a chave de testes por uma chave própria guardada nos segredos `CHAVE_BASE64`, `CHAVE_SENHA`, `CHAVE_APELIDO` e `CHAVE_SENHA_ITEM`.
