"""Typed recipe validation and deterministic transforms never interpret code."""
import copy
from django.test import SimpleTestCase
from modelanvil.data import recipes


def definition():
    return {'schema':recipes.SCHEMA,'name':'Document notes','steps':[
        {'id':'source','type':'source','format':'json'},
        {'id':'sample','type':'sample','input':'source','limit':3,'seed':42},
        {'id':'clean','type':'expression','input':'sample','operation':'strip'},
        {'id':'output','type':'output','input':'clean'}]}


class RecipeKernelTests(SimpleTestCase):
    def test_cycles_duplicate_ids_and_executable_expressions_are_refused(self):
        recipes.validate_recipe(definition())
        bad=[]
        graph=definition();graph['steps'][1]['input']='output';bad.append(graph)
        graph=definition();graph['steps'][1]['id']='source';bad.append(graph)
        graph=definition();graph['steps'][2]['operation']='eval';bad.append(graph)
        graph=definition();graph['steps'][1]['limit']=True;bad.append(graph)
        graph=definition();graph['steps'][1]['seed']=float('nan');bad.append(graph)
        for graph in bad:
            with self.assertRaises(ValueError):recipes.validate_recipe(graph)

    def test_json_and_code_validation_does_not_execute_generated_code(self):
        self.assertEqual(recipes.parse_generated('{"status":"ok"}','json'),{'status':'ok'})
        self.assertEqual(recipes.parse_generated('raise RuntimeError("not executed")','code'),'raise RuntimeError("not executed")')
        for text,kind in [('{"a":1,"a":2}','json'),('{"x":NaN}','json'),('unfinished =','code'),('','text')]:
            with self.assertRaises(ValueError):recipes.parse_generated(text,kind)

    def test_template_substitution_is_literal_and_types_are_checked(self):
        cell={'key':'first','value':'literal {{source}}','format':'text','trace':[], 'usage':{},
            'source':{'blocks':[{'type':'text','text':'Original source'}]}}
        result=recipes.transform(cell,{'id':'prompt','type':'template','template':'Use {{value}} and {{source}}'})
        self.assertEqual(result['value'],'Use literal {{source}} and Original source')
        graph=definition();graph['steps'].insert(2,{'id':'generated','type':'generate','input':'sample','output':'json','max_tokens':32,'seed':42})
        graph['steps'][3]['input']='generated'
        with self.assertRaisesMessage(ValueError,'text only'):recipes.validate_recipe(graph)


def qa_definition():
    return {'schema':recipes.SCHEMA,'name':'Q&A from documents','steps':[
        {'id':'source','type':'source','format':'pdf'},
        {'id':'passages','type':'chunk','input':'source','max_characters':400,'overlap':40},
        {'id':'sample','type':'sample','input':'passages','limit':16,'seed':42},
        {'id':'prompt','type':'template','input':'sample','template':'Passage: {{value}}'},
        {'id':'pairs','type':'generate','input':'prompt','output':'json','max_tokens':256,'seed':42},
        {'id':'check','type':'validate','input':'pairs','required_keys':[]},
        {'id':'output','type':'output','input':'check','format':'chat'}]}


class DocumentQaTests(SimpleTestCase):
    def cell(self, text):
        return {'key':'doc','value':text,'format':'text','trace':['source'],'usage':{},
                'source':{'sample_id':'s1','source_group_id':'g1','blocks':[{'type':'text','text':text,'location':{'page':2}}],
                          'provenance':{'source_record_key':'manual.pdf','source_snapshot_ref':'sha256:'+'a'*64}}}

    def test_qa_recipe_validates_and_chat_output_needs_json(self):
        recipes.validate_recipe(qa_definition())
        graph=qa_definition();graph['steps'][4]['output']='text'
        with self.assertRaisesMessage(ValueError,'Chat output'):recipes.validate_recipe(graph)
        for change in ({'max_characters':100},{'max_characters':400,'overlap':300},{'max_characters':True}):
            graph=qa_definition();graph['steps'][1]={'id':'passages','type':'chunk','input':'source',**change}
            with self.assertRaisesMessage(ValueError,'Chunking'):recipes.validate_recipe(graph)
        graph=qa_definition();graph['steps'][-1]['format']='parquet'
        with self.assertRaises(ValueError):recipes.validate_recipe(graph)

    def test_passages_respect_boundaries_overlap_and_keep_their_source(self):
        text='\n\n'.join(f'Paragraph {i}. '+'word '*60 for i in range(6))
        cells=recipes.chunk_cells([self.cell(text)],{'id':'passages','max_characters':400,'overlap':40})
        self.assertGreater(len(cells),3)
        self.assertTrue(all(len(c['value'])<=400 for c in cells))
        self.assertTrue(all(not c['value'].startswith(('ord ','rd ')) for c in cells))
        self.assertEqual({c['source']['source_group_id'] for c in cells},{'g1'})
        self.assertEqual([c['passage'] for c in cells],list(range(len(cells))))
        self.assertEqual(len({c['key'] for c in cells}),len(cells))
        joined=' '.join(c['value'] for c in cells)
        for i in range(6):self.assertIn(f'Paragraph {i}.',joined)

    def test_passage_limit_is_enforced(self):
        with self.assertRaisesMessage(ValueError,'more than 128 passages'):
            recipes.chunk_cells([self.cell('word '*40000)],{'id':'p','max_characters':200,'overlap':0})

    def test_overlapping_passages_keep_every_character_without_whitespace(self):
        # Word-boundary snapping must never advance past the end of the emitted window:
        # text with no whitespace (CJK, minified code, base64) used to be silently dropped.
        text='あ'*500
        cells=recipes.chunk_cells([self.cell(text)],{'id':'p','max_characters':200,'overlap':50})
        self.assertEqual(''.join(c['value'] for c in cells),text)
        self.assertTrue(all(len(c['value'])<=200 for c in cells))

    def test_question_answer_json_becomes_trainable_conversations(self):
        good={**self.cell(''),'value':{'pairs':[{'question':'When?','answer':'At 14:30.'},{'question':'Who?','answer':'Ops.'}]},'format':'json','passage':3}
        single={**self.cell(''),'key':'other','value':{'question':' Why? ','answer':' Safety. '},'format':'json'}
        bad={**self.cell(''),'key':'bad','value':{'question':'Only a question'},'format':'json'}
        chat,rejected=recipes.chat_rows([good,single,bad])
        self.assertEqual([c['value'] for c in chat],[('When?','At 14:30.'),('Who?','Ops.'),('Why?','Safety.')])
        self.assertEqual(rejected[0]['reason'],'chat_output_missing_question_or_answer')
        rows=recipes.envelopes(chat,recipe_sha='r',model_sha='m',runtime='rt')
        self.assertEqual([[b['role'] for b in r['blocks']] for r in rows],[['user','assistant']]*3)
        self.assertEqual(rows[0]['blocks'][1]['location'],{'source_path':'manual.pdf','page':2})
        self.assertEqual(rows[0]['metadata']['passage'],3)
        self.assertEqual(len({r['sample_id'] for r in rows}),3)
        from contracts import validate_envelope
        for row in rows:validate_envelope(row)
        from modelanvil.data.training_import import tokenize_blocks
        class Tokenizer:
            chat_template=None
            def __call__(self,text,add_special_tokens=False,return_offsets_mapping=True):
                return {'input_ids':[ord(c) for c in text],'offset_mapping':[(i,i+1) for i in range(len(text))]}
        text,ids,labels=tokenize_blocks(rows[0]['blocks'],Tokenizer())
        self.assertEqual(''.join(chr(t) for t in labels if t!=-100),'At 14:30.\n')
        for value in ([],[{'question':'q','answer':'a'}]*9,'text'):
            with self.assertRaises(ValueError):recipes.qa_pairs(value)
