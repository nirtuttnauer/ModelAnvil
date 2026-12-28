import type { Rows } from './column.ts';

/** Trying a model, calling it from an app and changing which version is live. [English, Hebrew, Spanish, German] */
export const use = {
  'use.try.label': ['Try version {version} with a message', 'נסו את גרסה {version} עם הודעה', 'Prueba la versión {version} con un mensaje', 'Version {version} mit einer Nachricht ausprobieren'],
  'use.try.ask': ['Get the answer', 'קבלת התשובה', 'Ver la respuesta', 'Antwort holen'],
  'use.try.busy': ['Answering…', 'עונה…', 'Respondiendo…', 'Antwortet…'],
  'use.try.chat': ['Open in the Playground', 'פתיחה במגרש המשחקים', 'Abrir en Playground', 'Im Playground öffnen'],
  'use.try.empty': ['The model gave an empty answer.', 'המודל נתן תשובה ריקה.', 'El modelo dio una respuesta vacía.', 'Das Modell gab eine leere Antwort.'],
  'use.try.notLabel': ['Not one of its labels', 'לא אחת מהתוויות שלו', 'No es una de sus etiquetas', 'Keines seiner Labels'],
  'use.try.by': ['Version {version} answered.', 'גרסה {version} ענתה.', 'Respondió la versión {version}.', 'Version {version} hat geantwortet.'],

  'use.title': ['Use it in an app', 'שימוש באפליקציה', 'Úsalo en una app', 'In einer App nutzen'],
  'use.intro': ['Your app sends a message to this address and the live version answers. The name stays the same when another version goes live.', 'האפליקציה שלכם שולחת הודעה לכתובת הזו, והגרסה הפעילה עונה. השם לא משתנה כשגרסה אחרת הופכת לפעילה.', 'Tu app envía un mensaje a esta dirección y responde la versión en uso. El nombre no cambia cuando otra versión entra en uso.', 'Ihre App schickt eine Nachricht an diese Adresse, und die Live-Version antwortet. Der Name bleibt gleich, wenn eine andere Version live geht.'],
  'use.address': ['Address', 'כתובת', 'Dirección', 'Adresse'],
  'use.address.here': ['Works only on this computer, and only while ModelAnvil is open. For other computers, run ModelAnvil on a server.', 'פועלת רק במחשב הזה, ורק כל עוד ModelAnvil פתוח. כדי לגשת ממחשבים אחרים, הריצו את ModelAnvil על שרת.', 'Solo funciona en este ordenador y mientras ModelAnvil esté abierto. Para otros ordenadores, ejecuta ModelAnvil en un servidor.', 'Funktioniert nur auf diesem Computer und nur, solange ModelAnvil geöffnet ist. Für andere Computer betreiben Sie ModelAnvil auf einem Server.'],
  'use.address.server': ['Works from any computer that can reach {host}, as long as that server runs.', 'פועלת מכל מחשב שיכול להגיע אל {host}, כל עוד השרת הזה פועל.', 'Funciona desde cualquier ordenador que llegue a {host}, mientras ese servidor esté en marcha.', 'Funktioniert von jedem Computer, der {host} erreicht, solange dieser Server läuft.'],
  'use.model': ['Model name', 'שם המודל', 'Nombre del modelo', 'Modellname'],
  'use.key': ['API key', 'מפתח API', 'Clave de API', 'API-Schlüssel'],
  'use.key.create': ['Create a key for this project', 'יצירת מפתח לפרויקט הזה', 'Crear una clave para este proyecto', 'Schlüssel für dieses Projekt erstellen'],
  'use.key.why': ['It is shown once, so create it when you are ready to copy it.', 'המפתח מוצג פעם אחת, אז צרו אותו כשתהיו מוכנים להעתיק.', 'Se muestra una sola vez: créala cuando puedas copiarla.', 'Er wird nur einmal angezeigt. Erstellen Sie ihn, wenn Sie ihn gleich kopieren können.'],
  'use.key.once': ['Shown once, here and in the code. It can chat with this project\'s models only.', 'מוצג פעם אחת, כאן ובקוד. הוא יכול לשוחח רק עם המודלים של הפרויקט הזה.', 'Se muestra una vez, aquí y en el código. Solo sirve para hablar con los modelos de este proyecto.', 'Wird einmal angezeigt, hier und im Code. Er kann nur mit den Modellen dieses Projekts chatten.'],
  'use.example': ['Example request', 'בקשה לדוגמה', 'Petición de ejemplo', 'Beispielanfrage'],

  'use.sample': ['Write your message here.', 'כתבו כאן את ההודעה שלכם.', 'Escribe aquí tu mensaje.', 'Schreiben Sie hier Ihre Nachricht.'],
  'use.copy': ['Copy code', 'העתקת הקוד', 'Copiar código', 'Code kopieren'],
  'use.copied': ['Code copied.', 'הקוד הועתק.', 'Código copiado.', 'Code kopiert.'],

  'use.live': ['Change the live version', 'שינוי הגרסה הפעילה', 'Cambiar la versión en uso', 'Live-Version ändern'],
  'use.live.now': ['Version {version} answers your apps now.', 'גרסה {version} עונה עכשיו לאפליקציות שלכם.', 'La versión {version} responde ahora a tus apps.', 'Version {version} antwortet jetzt Ihren Apps.'],
  'use.changes': ['Recent changes', 'שינויים אחרונים', 'Cambios recientes', 'Letzte Änderungen'],
  'use.changed.deploy': ['{version} went live', '{version} הפכה לפעילה', '{version} entró en uso', '{version} ging live'],
  'use.changed.settings': ['Settings changed for {version}', 'ההגדרות השתנו עבור {version}', 'Cambió la configuración de {version}', 'Einstellungen für {version} geändert'],
  'use.changed.rollback': ['Went back to {version}', 'חזרה אל {version}', 'Se volvió a {version}', 'Zurück zu {version}'],
  'use.changed.canary': ['{version} went live after a trial on part of the traffic', '{version} הפכה לפעילה אחרי ניסוי על חלק מהתעבורה', '{version} entró en uso tras una prueba con parte del tráfico', '{version} ging nach einem Test mit einem Teil der Anfragen live'],
  'use.back': ['Go back to {version}', 'חזרה אל {version}', 'Volver a {version}', 'Zurück zu {version}'],
  'use.back.plain': ['Go back', 'חזרה לגרסה קודמת', 'Volver atrás', 'Zurück'],
  'use.back.yes': ['Yes, go back', 'כן, לחזור', 'Sí, volver', 'Ja, zurück'],
  'use.back.confirm': ['Apps that call "{name}" get {version} from their next request on. Nothing is deleted.', 'אפליקציות שקוראות ל-"{name}" יקבלו את {version} החל מהבקשה הבאה. שום דבר לא נמחק.', 'Las apps que llaman a "{name}" recibirán {version} desde su próxima petición. No se borra nada.', 'Apps, die „{name}“ aufrufen, bekommen ab der nächsten Anfrage {version}. Nichts wird gelöscht.'],
  'use.back.none': ['No earlier version was live under this name.', 'לא הייתה גרסה קודמת פעילה בשם הזה.', 'No hubo ninguna versión anterior en uso con este nombre.', 'Unter diesem Namen war keine frühere Version live.'],
} satisfies Rows;
