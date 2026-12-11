"""Document properties (author, title, dates) for the generated Word, PowerPoint and Excel files."""
import datetime

AUTHOR = "Muhammad Haris Saeed"


def set_core(props, title, subject="MS Thesis (CT-5002), NED University"):
    """python-docx / python-pptx core properties."""
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0, tzinfo=None)
    props.author = props.last_modified_by = AUTHOR
    props.title, props.subject = title, subject
    props.comments = props.keywords = props.category = ""
    props.created = props.modified = now
    props.revision = 1


def set_xlsx(wb, title):
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0, tzinfo=None)
    p = wb.properties
    p.creator = p.lastModifiedBy = AUTHOR
    p.title, p.created, p.modified = title, now, now


def fix_core_rel(doc):
    """Some templates (saved by LibreOffice) link their core properties with a non-standard relationship type
    (.../officedocument/2006/relationships/metadata/core-properties) that python-docx does not recognise; it then
    adds a second docProps/core.xml and Word reports the file as corrupt. Re-label the existing link."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    for rel in doc.part.package.rels.values():
        if rel.reltype != RT.CORE_PROPERTIES and rel.reltype.endswith("/metadata/core-properties"):
            rel._reltype = RT.CORE_PROPERTIES
