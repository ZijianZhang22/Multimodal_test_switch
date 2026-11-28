import pathlib,sys,unittest
from types import SimpleNamespace
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from dataset_core import (correct_letter,selected_unique_images,make_prompt,retrieval_prompt,
                          parse_prediction,normalized_short,score,audit_rows)
from prepare_data import records_from_dataset

class FakeDataset:
    def __init__(self,data):
        self.data=data
        self.column_names=list(data[0])
    def select_columns(self,keep):
        return FakeDataset([{k:x[k] for k in keep} for x in self.data])
    def __iter__(self):return iter(self.data)

class TestDatasets(unittest.TestCase):
    def test_letter(self):
        self.assertEqual(correct_letter('(F)',['1','2','3','4','5','6']),'F')
        self.assertEqual(correct_letter('left',['right','left']),'B')
        with self.assertRaises(ValueError):correct_letter('(G)',['1','2'])
    def test_split_disjoint_even_with_same_image_multiple_questions(self):
        rec=[{'id':str(i),'image_id':str(i//2),'question_en':'Q','answer':'A'} for i in range(40)]
        s=selected_unique_images(rec,5,7,2026)
        self.assertEqual(len(s['tune']),5)
        self.assertEqual(len(s['test']),7)
        self.assertFalse({x['image_id'] for x in s['tune']}&{x['image_id'] for x in s['test']})
        self.assertEqual(s,selected_unique_images(rec,5,7,2026))
    def test_binary_format(self):
        d=FakeDataset([{'image':'123.jpg','image_link':'http://images.cocodataset.org/val2017/123.jpg',
                        'caption':'The cat is above the dog.','label':0,'relation':'above'}])
        x=records_from_dataset(d,'vsr')[0]
        self.assertEqual(x['answer'],'B')
        self.assertEqual(x['answer_type'],'binary')
        self.assertEqual(x['category'],'above')
    def test_gqa_is_not_converted_to_multiple_choice(self):
        d=FakeDataset([{'question_id':'question001','question':'What color is the coat?','answer':'red','image':{'bytes':b'same-image'}},
                       {'question_id':'question002','question':'Where is it?','answer':'left','image':{'bytes':b'same-image'}}])
        r=records_from_dataset(d,'gqa')
        self.assertTrue(all(x['answer_type']=='short' for x in r))
        self.assertEqual(len({x['image_id'] for x in r}),1)
        self.assertNotEqual(r[0]['id'],r[1]['id'])
    def test_gqa_rejects_missing_image_identity(self):
        d=FakeDataset([{'question_id':'q1','question':'What?','answer':'yes'}])
        with self.assertRaises(ValueError):records_from_dataset(d,'gqa')
    def test_vsr_coco_url_validation(self):
        from prepare_data import save_image
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as t:
            row={'image_id':'fake','image_link':'https://evil.example/train2017/000000000001.jpg'}
            with self.assertRaises(ValueError):save_image(None,row,'vsr',Path(t))
    def test_cvbench_answer(self):
        d=FakeDataset([{'idx':14,'question':'Count the people','choices':['0','1','2'],
                        'answer':'(C)','task':'count','source':'COCO','source_filename':'file.jpg',
                        'filename':'img/a.png'}])
        r=records_from_dataset(d,'cvbench')[0]
        self.assertEqual(r['answer'],'C')
    def test_multiple_choice_parsing(self):
        self.assertEqual(parse_prediction('Answer: (C)','letter'),'C')
        self.assertEqual(parse_prediction('B. yes','binary'),'B')
        self.assertEqual(parse_prediction('The answer is A','letter'),'')
    def test_short_answer_scoring(self):
        self.assertEqual(normalized_short('The red.'),'red')
        self.assertEqual(score(parse_prediction('red.','short'),'red','short'),1)
        self.assertEqual(score(parse_prediction('brown','short'),'red','short'),0)
    def test_prompt_and_unrelated_caption(self):
        p=make_prompt('Is the car left of the bus?','en','binary',['True','False'])
        self.assertIn('(B) False',p)
        s=retrieval_prompt(p,['A person holding a ball.'],'binary')
        self.assertIn('OTHER',s)
        self.assertIn('NOT facts',s)
    def test_bad_answer_type(self):
        with self.assertRaises(ValueError):make_prompt('Q','en','bad')
        with self.assertRaises(ValueError):make_prompt('Q','zh','letter',[])
    def test_reject_short_split(self):
        with self.assertRaises(ValueError):selected_unique_images([],1,2,12)
    def test_non_answer(self):
        self.assertEqual(parse_prediction('','short'),'')
        self.assertEqual(parse_prediction('**','letter'),'')

if __name__=='__main__':unittest.main()