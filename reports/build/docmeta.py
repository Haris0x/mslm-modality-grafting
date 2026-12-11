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
