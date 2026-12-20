"""Local-only demo. Uses exactly the index and models from run.py."""
from extend import *
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import parse_qs,urlsplit
from html import escape
dims=pd.read_csv(out/'dimensions.csv')
engine=Engine(int(dims.loc[dims.mrr.idxmax(),'d']))
U=engine.features(df.summary.iloc[tr])
policies={q:learn(U,20,60,q,5)[0] for q in [0,2]}
class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        q=parse_qs(urlsplit(self.path).query).get('q',['How can I fill missing cells with the median?'])[0][:400]
        X=engine.features([q])
        result={'BM25':X[:,:,1]}
        for policy,model in policies.items():
            a,_=rankmodel(X,model,20,60,policy,5)
            result[str(policy)]=-a.argsort(axis=1)
        html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>API 检索实验室</title><style>body{margin:5% auto;width:90%;max-width:1120px;background:#f1f5f8;color:#15314c;font:16px/1.6 system-ui}b,summary{color:#007567}form,main{display:flex;gap:15px;flex-wrap:wrap}section{background:white;padding:20px;flex:1;min-width:260px;border-radius:14px}input{flex:1;padding:14px;border:1px solid #739699;border-radius:9px;font-size:16px}button{background:#007567;color:white;border:none;border-radius:8px;padding:10px;cursor:pointer}details{padding:10px 0;border-top:1px solid #dde6ee;overflow-wrap:anywhere}summary{cursor:pointer}small{color:#526980}</style>
<b>DOCUMENT SEARCH　 /　 scikit-learn 1.8.0</b><h1>同一个问题，三种排序</h1>输入英文任务，点击类名查看原始摘要。后两列使用第二阶段相同的 85 条训练查询。"""
        html+=f'<form><input required name=q maxlength=400 value="{escape(q)}"><button>检索 208 篇文档</button></form><p>'
        from urllib.parse import quote
        for label,i in [('缺失值',1),('类别编码',6),('降维',15),('调参',33)]:
            html+=f' <a href="/?q={quote(list(test.values())[i])}">{label}</a>　'
        for key in ['CategoricalNB','QuantileRegressor','LabelEncoder']:
            html+=f' <a href="/?q={quote(extra[key])}">{key}</a>　'
        html+='</p><main>'
        if not engine.char.transform([q]).nnz:html+='没有匹配的字符片段，请换用英文关键词。'
        else:
            for k,title in [('BM25','BM25 词项检索'),('0','融合后重排 · q=0'),('2','保留候选后重排 · q=2')]:
                html+='<section><h3>'+title+'</h3>'
                if k=='BM25' and not result[k].any():html+='无匹配词项'
                else:
                    for i,j in enumerate(order(result[k])[0,:5]):
                        html+=f'<details {"open" if i==0 else ""}><summary>{i+1}　{names[j]}</summary>{escape(df.summary.iloc[j])}</details>'
                html+='</section>'
        data=(html+'</main><p>本地演示 · 仅检索英文文档，不调用外部服务。</p>').encode()
        self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(data)
if __name__=='__main__':
    import webbrowser
    srv=HTTPServer(('127.0.0.1',8794),Page)
    print('http://127.0.0.1:8794');webbrowser.open('http://127.0.0.1:8794');srv.serve_forever()
