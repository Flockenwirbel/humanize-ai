# Pages — dependency trees

Every page is the same three files; screens differ only by the section of `index.html` and the render function in `app.js`.

## 标注 list (`#/label`)
Entry: workbench/static/index.html:12:41
- workbench/static/style.css
- workbench/static/app.js:657:689 (cells, loadLabel)

## 段落对比 desk (`#/desk/<set>`)
Entry: workbench/static/index.html:12:31
- workbench/static/style.css
- workbench/static/app.js:691:793 (diffSpans, loadDesk, submitDesk)

## 写法归类 (`#/patterns`)
Entry: workbench/static/index.html:12:31
- workbench/static/style.css
- workbench/static/app.js:796:855

## 进度 (`#/stats`)
Entry: workbench/static/index.html:105:109
- workbench/static/style.css
- workbench/static/app.js:581:606

## 写作任务 (`#/tasks`)
Entry: workbench/static/index.html:62:76
- workbench/static/style.css
- workbench/static/app.js:156:250
